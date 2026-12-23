//! Pipeline completa di elaborazione di una pagina.
//!
//! Principio: **si stima in piccolo, si ricampiona una volta sola**.
//! Tutte le decisioni (foglio, orientamento, deskew, dewarp, rifilo,
//! illuminazione) vengono prese su un'immagine di analisi in grigio di circa
//! 1400 px, ricostruita ogni volta dalla sorgente con la geometria cumulata.
//! Alla fine prospettiva, rotazioni, dewarp e ritaglio sono composti in
//! un'unica mappa e il colore finale si ottiene con **un solo** passaggio
//! bilineare sull'originale, con la correzione di luce già fusa. Rispetto a
//! una catena di warp successivi a piena risoluzione è molto più veloce e
//! più nitido (nessuna interpolazione ripetuta).
//!
//! Ordine degli stadi (importante):
//! 1. rettifica prospettica del foglio;
//! 2. orientamento (0/90/180/270), perché deskew e dewarp assumono testo
//!    orizzontale;
//! 3. deskew fine;
//! 4. dewarp delle pagine curve;
//! 5. rifilo dei margini;
//! 6. render finale con illuminazione, colore e binarizzazione;
//! 7. metriche.

use std::time::Instant;

use scannio_core::geom::{Quad, H, P};
use scannio_core::image::{
    downscale_to, remap_gray, remap_rgb, remap_rgb_to_gray, rotate90_gray, sample_map, Gray, Rgb,
};
use scannio_core::types::{CropMode, Effect, PageAnalysis, ProcessParams};

use crate::{binarize, book, deskew, detect, dewarp, illum, orient, quality, spread};

/// Lato lungo dell'immagine di analisi.
const ANALYSIS_SIDE: f32 = 1400.0;

/// Risultato dell'elaborazione di una pagina.
#[derive(Clone, Debug)]
pub struct PageResult {
    pub image: Rgb,
    pub analysis: PageAnalysis,
    /// Pagina finale in grigio a risoluzione di analisi (hash, OCR rapido).
    pub preview: Gray,
}

/// Geometria cumulata: dal fotogramma finale (coordinate continue) alla
/// sorgente. `m` contiene prospettiva e rotazioni, `warp` il dewarp.
#[derive(Clone)]
struct Geo {
    m: H,
    w: f32,
    h: f32,
    warp: Option<dewarp::Grid>,
}

impl Geo {
    #[inline]
    fn map(&self, x: f32, y: f32) -> (f32, f32) {
        let (x, y) = match &self.warp {
            Some(g) => {
                let x = g.src_x(x);
                (x, y + g.dy(x, y))
            }
            None => (x, y),
        };
        let p = self.m.apply(P::new(x, y));
        (p.x, p.y)
    }

    /// Ruota il fotogramma di `q` quarti in senso orario (come `rotate90_*`).
    fn rot90(&mut self, q: u8) {
        let (w, h) = (self.w as f64, self.h as f64);
        let a = match q % 4 {
            1 => H::from_rows([0.0, 1.0, 0.0], [-1.0, 0.0, h], [0.0, 0.0, 1.0]),
            2 => H::from_rows([-1.0, 0.0, w], [0.0, -1.0, h], [0.0, 0.0, 1.0]),
            3 => H::from_rows([0.0, -1.0, w], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            _ => return,
        };
        self.m = self.m.mul(&a);
        if q % 2 == 1 {
            std::mem::swap(&mut self.w, &mut self.h);
        }
    }

    /// Sotto-fotogramma verticale `[x0, x0 + w)`: una pagina dello spread.
    fn sub(&self, x0: f32, w: f32) -> Geo {
        let t = H::from_rows([1.0, 0.0, x0 as f64], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
        Geo { m: self.m.mul(&t), w, h: self.h, warp: None }
    }

    /// Rotazione attorno al centro con tela espansa (come `rotate_*`).
    fn rotate(&mut self, deg: f32) {
        let (s, c) = (deg.to_radians() as f64).sin_cos();
        let (w, h) = (self.w as f64, self.h as f64);
        let nw = w * c.abs() + h * s.abs();
        let nh = w * s.abs() + h * c.abs();
        let (cx, cy, ncx, ncy) = (w / 2.0, h / 2.0, nw / 2.0, nh / 2.0);
        let a = H::from_rows(
            [c, s, cx - c * ncx - s * ncy],
            [-s, c, cy + s * ncx - c * ncy],
            [0.0, 0.0, 1.0],
        );
        self.m = self.m.mul(&a);
        self.w = nw as f32;
        self.h = nh as f32;
    }
}

/// Sorgente ridotta per l'analisi e fattori di scala.
struct Analysis {
    src: Gray,
    /// Scala sorgente ridotta / sorgente.
    ks: f32,
    /// Scala analisi / fotogramma a piena risoluzione.
    k: f32,
}

/// Salva un'immagine di analisi in `SCANNIO_DEBUG_DIR` (PGM), se impostata.
fn debug_dump(name: &str, g: &Gray) {
    if let Some(dir) = std::env::var_os("SCANNIO_DEBUG_DIR") {
        let mut data = format!("P5 {} {} 255
", g.w, g.h).into_bytes();
        data.extend_from_slice(&g.data);
        let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{name}.pgm")), data);
    }
}

fn render(geo: &Geo, an: &Analysis) -> Gray {
    let w = ((geo.w * an.k).round() as usize).max(8);
    let h = ((geo.h * an.k).round() as usize).max(8);
    let (k, ks) = (an.k, an.ks);
    remap_gray(&an.src, w, h, 255, |x, y| {
        let (sx, sy) = geo.map(x / k, y / k);
        (sx * ks, sy * ks)
    })
}

/// Elabora una singola pagina secondo i parametri indicati.
pub fn process_page(src: &Rgb, params: &ProcessParams) -> PageResult {
    process_page_with_quad(src, params, None)
}

/// Come [`process_page`], ma con il quadrilatero del foglio già noto
/// (tipicamente dal rilevamento per sottrazione dello sfondo).
pub fn process_page_with_quad(
    src: &Rgb,
    params: &ProcessParams,
    known_quad: Option<Quad>,
) -> PageResult {
    let (geo, an, view, analysis) = prepare(src, params, known_quad, false);
    finish(src, params, geo, &an, view, analysis, None)
}

/// Libro aperto: trova la piega e restituisce le due pagine (sinistra,
/// destra), ciascuna con il proprio deskew, dewarp e rifilo e con le dita
/// tolte dal margine esterno. Se l'immagine non è uno spread restituisce
/// una sola pagina, come [`process_page_with_quad`].
pub fn process_spread(src: &Rgb, params: &ProcessParams, known_quad: Option<Quad>) -> Vec<PageResult> {
    // Percorso ad alta precisione: rilevamento a due pagine indipendenti +
    // piega curva + rifinitura ad alta risoluzione + Coons patch per pagina.
    if params.crop != CropMode::None && known_quad.is_none() {
        let gray = Gray::from_rgb(src);
        let cfg = detect::DetectConfig::default();
        if let Some(coarse) = spread::detect_spread_detailed(&gray, &cfg) {
            if coarse.confidence >= 0.25 {
                let sp = spread::refine_spread(&gray, &coarse, 1600);
                log::debug!(
                    "spread dettagliato: conf={:.3} sx={:?} dx={:?}",
                    sp.confidence,
                    sp.left.quad.corners(),
                    sp.right.quad.corners()
                );
                let build_page = |page: &spread::PageSpread| -> (Geo, Analysis, Gray, PageAnalysis) {
                    let q = page.quad;
                    let (pw, ph) = q.size_estimate();
                    let (ow, oh) = capped_size(pw, ph, 6000);
                    let rect = [
                        P::new(0.0, 0.0),
                        P::new(ow as f32, 0.0),
                        P::new(ow as f32, oh as f32),
                        P::new(0.0, oh as f32),
                    ];
                    let m = H::from_quad_to_quad(&rect, &q.corners()).unwrap_or_else(H::identity);
                    let mut geo = Geo {
                        m,
                        w: ow as f32,
                        h: oh as f32,
                        warp: None,
                    };
                    let k = (ANALYSIS_SIDE / geo.w.max(geo.h)).min(1.0);
                    let side = ((gray.w.max(gray.h) as f32 * k).ceil() as usize).max(64);
                    let (asrc, ks) = downscale_to(&gray, side);
                    let an = Analysis { src: asrc, ks, k };
                    let mut view = render(&geo, &an);
                    let mut analysis = PageAnalysis {
                        quad: Some(q),
                        confidence: sp.confidence,
                        ..Default::default()
                    };
                    if let Some(q) = params.force_quarters {
                        geo.rot90(q % 4);
                        view = rotate90_gray(&view, q % 4);
                        analysis.rotate_quarters = q % 4;
                    } else if params.auto_rotate {
                        let o = orient::detect(&view);
                        analysis.orient_confidence = o.confidence;
                        if o.quarters != 0 && o.confidence > 0.02 {
                            geo.rot90(o.quarters);
                            view = rotate90_gray(&view, o.quarters);
                            analysis.rotate_quarters = o.quarters;
                        }
                    }
                    (geo, an, view, analysis)
                };

                let ((l_geo, l_an, l_view, mut l_a), (r_geo, r_an, r_view, mut r_a)) =
                    rayon::join(|| build_page(&sp.left), || build_page(&sp.right));
                let upside_down = l_a.rotate_quarters == 2 && r_a.rotate_quarters == 2;
                let (first, second) = if upside_down {
                    r_a.book_page = 1;
                    l_a.book_page = 2;
                    rayon::join(
                        || finish(src, params, r_geo, &r_an, r_view, r_a, Some(book::Side::Left)),
                        || finish(src, params, l_geo, &l_an, l_view, l_a, Some(book::Side::Right)),
                    )
                } else {
                    l_a.book_page = 1;
                    r_a.book_page = 2;
                    rayon::join(
                        || finish(src, params, l_geo, &l_an, l_view, l_a, Some(book::Side::Left)),
                        || finish(src, params, r_geo, &r_an, r_view, r_a, Some(book::Side::Right)),
                    )
                };
                return vec![first, second];
            }
        }
    }

    let (geo, an, view, analysis) = prepare(src, params, known_quad, true);
    let Some(g) = book::find_gutter(&view) else {
        return vec![finish(src, params, geo, &an, view, analysis, None)];
    };
    let gx = g.x / an.k;
    log::debug!("spread: piega a {gx:.0} px (conf {:.2})", g.confidence);
    let split = g.x.round() as i32;
    let left_view = view.crop(0, 0, split, view.h as i32);
    let right_view = view.crop(split, 0, view.w as i32 - split, view.h as i32);
    let (left, right) = rayon::join(
        || {
            let mut a = analysis.clone();
            a.book_page = 1;
            finish(src, params, geo.sub(0.0, gx), &an, left_view, a, Some(book::Side::Left))
        },
        || {
            let mut a = analysis.clone();
            a.book_page = 2;
            finish(src, params, geo.sub(gx, geo.w - gx), &an, right_view, a, Some(book::Side::Right))
        },
    );
    vec![left, right]
}

/// Rilevamento, rettifica e orientamento: tutto ciò che vale per l'intera
/// inquadratura (una pagina o uno spread).
fn prepare(
    src: &Rgb,
    params: &ProcessParams,
    known_quad: Option<Quad>,
    spread: bool,
) -> (Geo, Analysis, Gray, PageAnalysis) {
    let t = Instant::now();
    let mut analysis = PageAnalysis::default();
    let gray = Gray::from_rgb(src);

    // 1. Rilevamento del foglio e rettifica prospettica.
    let mut quad = known_quad;
    if params.crop != CropMode::None && quad.is_none() {
        let cfg = detect::DetectConfig::default();
        let det = if spread { detect::detect_spread(&gray, &cfg) } else { detect::detect_page(&gray, &cfg) };
        if let Some(det) = det {
            log::debug!(
                "rilevamento: metodo={:?} conf={:.3} area={:.3} quad={:?}",
                det.method,
                det.confidence,
                det.area_frac(src.w, src.h),
                det.quad.corners()
            );
            if det.confidence >= 0.25 {
                quad = Some(det.quad);
                analysis.confidence = det.confidence;
            }
        }
    }
    analysis.quad = quad;
    let full = Geo {
        m: H::identity(),
        w: src.w as f32,
        h: src.h as f32,
        warp: None,
    };
    let mut geo = match quad {
        Some(q) => {
            let (qw, qh) = q.size_estimate();
            let (ow, oh) = capped_size(qw, qh, 6000);
            let rect = [
                P::new(0.0, 0.0),
                P::new(ow as f32, 0.0),
                P::new(ow as f32, oh as f32),
                P::new(0.0, oh as f32),
            ];
            match H::from_quad_to_quad(&rect, &q.corners()) {
                Some(m) => Geo {
                    m,
                    w: ow as f32,
                    h: oh as f32,
                    warp: None,
                },
                None => full,
            }
        }
        None => full,
    };
    log::debug!("tempo rilevamento: {} ms", t.elapsed().as_millis());

    let k = (ANALYSIS_SIDE / geo.w.max(geo.h)).min(1.0);
    let side = ((gray.w.max(gray.h) as f32 * k).ceil() as usize).max(64);
    let (asrc, ks) = downscale_to(&gray, side);
    drop(gray);
    let an = Analysis { src: asrc, ks, k };
    let mut view = render(&geo, &an);
    debug_dump("1_rect", &view);

    // 2. Orientamento: imposto (pagina già vista, ruotata a mano) o stimato.
    if let Some(q) = params.force_quarters {
        geo.rot90(q % 4);
        view = rotate90_gray(&view, q % 4);
        analysis.rotate_quarters = q % 4;
    } else if params.auto_rotate {
        let o = orient::detect(&view);
        analysis.orient_confidence = o.confidence;
        if o.quarters != 0 && o.confidence > 0.02 {
            geo.rot90(o.quarters);
            view = rotate90_gray(&view, o.quarters);
            analysis.rotate_quarters = o.quarters;
        }
        log::debug!("orientamento: quarti={} conf={:.2}", o.quarters, o.confidence);
    }
    (geo, an, view, analysis)
}

/// Deskew, dewarp, rifilo, render finale e metriche di una pagina.
/// `book` indica il lato della pagina in uno spread (dita sul margine esterno).
fn finish(
    src: &Rgb,
    params: &ProcessParams,
    mut geo: Geo,
    an: &Analysis,
    mut view: Gray,
    mut analysis: PageAnalysis,
    book: Option<book::Side>,
) -> PageResult {
    let t_all = Instant::now();
    let t = Instant::now();
    let k = an.k;
    let render = |geo: &Geo| render(geo, an);

    // 3. Deskew iterato: il residuo si ri-stima sull'immagine ricostruita
    //    dalla sorgente (nessuna interpolazione accumulata).
    if params.deskew {
        let mut total = 0.0f32;
        for pass in 0..2 {
            let est = deskew::estimate_skew(&view, 6.0);
            log::debug!(
                "deskew pass {pass}: angolo={:.2} conf={:.2}",
                est.angle_deg,
                est.confidence
            );
            if est.confidence < 0.15 || est.angle_deg.abs() < 0.05 {
                break;
            }
            geo.rotate(est.angle_deg);
            total += est.angle_deg;
            view = render(&geo);
            debug_dump(&format!("2_deskew{pass}"), &view);
        }
        analysis.skew_deg = total;
    }

    // 4. Dewarp delle pagine curve (campo 2D dalle righe di testo).
    if params.dewarp {
        // Focale tipica di una camera da documenti (~55° di campo) sul lato
        // lungo, riportata alla scala dell'analisi.
        let focal = src.w.max(src.h) as f32 * 0.95 * k;
        if let Some(grid) = dewarp::estimate_grid(&view, focal, book.is_some()) {
            analysis.curvature = grid.amplitude / k;
            let grid = grid.scaled(1.0 / k);
            geo.w = grid.out_w;
            geo.warp = Some(grid);
            view = render(&geo);
        }
    }

    // 5. Rifilo dei margini residui (bordo camera o tela della rotazione).
    let (mut ox, mut oy, mut cw, mut ch) = (0.0f32, 0.0f32, geo.w, geo.h);
    if params.crop != CropMode::None {
        if let Some((x0, y0, x1, y1)) = content_bbox(&view, 0.008) {
            view = view.crop(x0 as i32, y0 as i32, (x1 - x0) as i32, (y1 - y0) as i32);
            ox = x0 as f32 / k;
            oy = y0 as f32 / k;
            cw = (x1 - x0) as f32 / k;
            ch = (y1 - y0) as f32 / k;
        }
    }
    log::debug!("tempo analisi: {} ms", t.elapsed().as_millis());
    let t = Instant::now();

    // 6. Render finale: geometria + luce + effetto in un solo passaggio.
    let (ow, oh) = ((cw.round() as usize).max(16), (ch.round() as usize).max(16));
    let map = |x: f32, y: f32| geo.map(x + ox, y + oy);
    let (fw, fh) = (ow as f32, oh as f32);
    let fingers = book.and_then(|side| {
        book::finger_mask(view.w, view.h, side, |x, y| {
            let (sx, sy) = map((x as f32 + 0.5) / k, (y as f32 + 0.5) / k);
            scannio_core::image::bilinear_rgb_f(src, sx - 0.5, sy - 0.5)
        })
    });
    analysis.fingers_removed = fingers.is_some();
    // Pixel coperti da un dito: carta bianca.
    let finger = |x: usize, y: usize| match &fingers {
        Some(m) => {
            let mx = ((x as f32 * k) as usize).min(m.w - 1);
            let my = ((y as f32 * k) as usize).min(m.h - 1);
            m.data[my * m.w + mx] != 0
        }
        None => false,
    };
    let image = match params.effect {
        Effect::Photo => remap_rgb(src, ow, oh, 255, map, |_, _, c| {
            [(c[0] + 0.5) as u8, (c[1] + 0.5) as u8, (c[2] + 0.5) as u8]
        }),
        Effect::Color => {
            let s = 0.92f32;
            let bg = illum::background_small(&view, 0.07);
            let neutral = paper_gains(src, &view, &map, k, 0.6, 1.7);
            let nc = neutral.map(|g| 1.0 + (g - 1.0) * s);
            remap_rgb(src, ow, oh, 255, map, |x, y, c| {
                if finger(x, y) {
                    return [255; 3];
                }
                let b = sample_map(&bg, (x as f32 + 0.5) / fw, (y as f32 + 0.5) / fh).max(10.0);
                let mixed = (1.0 - s) + s * 255.0 / b;
                [
                    (c[0] * mixed * nc[0] + 0.5).min(255.0) as u8,
                    (c[1] * mixed * nc[1] + 0.5).min(255.0) as u8,
                    (c[2] * mixed * nc[2] + 0.5).min(255.0) as u8,
                ]
            })
        }
        Effect::Grayscale | Effect::BlackAndWhite => {
            let bg = illum::background_small(&view, 0.07);
            let g = paper_gains(src, &view, &map, k, 0.55, 1.8);
            // Luma dei guadagni: il fondo stimato sul grigio non bilanciato
            // va scalato della stessa quantità.
            let gl = 0.299 * g[0] + 0.587 * g[1] + 0.114 * g[2];
            let wr = [0.299 * g[0] / gl, 0.587 * g[1] / gl, 0.114 * g[2] / gl];
            let (lo, scale) = if params.effect == Effect::Grayscale {
                let flat = illum::flatten(&view, 1.0);
                let lo = scannio_core::image::percentile(&flat, 0.4) as f32;
                let hi = scannio_core::image::percentile(&flat, 99.7) as f32;
                if hi - lo < 8.0 {
                    (0.0, 1.0)
                } else {
                    (lo, 255.0 / (hi - lo))
                }
            } else {
                (0.0, 1.0)
            };
            let out = remap_rgb_to_gray(src, ow, oh, 255, map, |x, y, c| {
                if finger(x, y) {
                    return 255;
                }
                let b = sample_map(&bg, (x as f32 + 0.5) / fw, (y as f32 + 0.5) / fh).max(12.0);
                let v = (wr[0] * c[0] + wr[1] * c[1] + wr[2] * c[2]) * 255.0 / b;
                ((v - lo) * scale + 0.5).clamp(0.0, 255.0) as u8
            });
            if params.effect == Effect::BlackAndWhite {
                let bin = binarize::binarize_auto(&out, 0.035);
                // Solo granelli del sensore: i puntini delle "i" e i punti
                // fermi (~3x3 px a 300 dpi) devono restare.
                let min_area = ((bin.w * bin.h) as f32 / 1_500_000.0).max(3.0) as usize;
                binarize::despeckle(&bin, min_area).to_rgb()
            } else {
                out.to_rgb()
            }
        }
    };
    let mut image = image;
    if matches!(params.effect, Effect::Color | Effect::Grayscale) {
        scannio_core::image::sharpen_luma(&mut image, 0.7);
    }
    params.tone.apply(&mut image.data);
    log::debug!("tempo render finale: {} ms", t.elapsed().as_millis());
    log::debug!("tempo totale pipeline: {} ms", t_all.elapsed().as_millis());

    // 7. Metriche (sull'immagine di analisi: statistiche, non pixel).
    let m = quality::metrics(&view);
    analysis.ink_ratio = m.ink_ratio;
    analysis.sharpness = m.sharpness;
    analysis.blank = m.blank;
    let dpi = if params.dpi > 1.0 { params.dpi } else { 300.0 };
    analysis.page_format =
        quality::page_format(image.w as f32, image.h as f32, dpi).map(|f| f.name.to_string());

    PageResult {
        image,
        analysis,
        preview: view,
    }
}

/// Guadagni per canale che rendono neutra la carta (pixel più chiari).
fn paper_gains<F: Fn(f32, f32) -> (f32, f32)>(
    src: &Rgb,
    view: &Gray,
    map: &F,
    k: f32,
    lo: f64,
    hi: f64,
) -> [f32; 3] {
    let mut hist = [0u32; 256];
    for v in &view.data {
        hist[*v as usize] += 1;
    }
    let target = view.data.len() as f32 * 0.92;
    let mut acc = 0f32;
    let mut thr = 200u8;
    for (i, &c) in hist.iter().enumerate() {
        acc += c as f32;
        if acc >= target {
            thr = i as u8;
            break;
        }
    }
    let mut sum = [0f64; 3];
    let mut n = 0f64;
    for y in (0..view.h).step_by(3) {
        for x in (0..view.w).step_by(3) {
            if view.data[y * view.w + x] < thr {
                continue;
            }
            let (sx, sy) = map((x as f32 + 0.5) / k, (y as f32 + 0.5) / k);
            if sx < 0.0 || sy < 0.0 || sx >= src.w as f32 || sy >= src.h as f32 {
                continue;
            }
            let px = src.get(sx as usize, sy as usize);
            for c in 0..3 {
                sum[c] += px[c] as f64;
            }
            n += 1.0;
        }
    }
    if n < 16.0 {
        return [1.0; 3];
    }
    let mean = [sum[0] / n, sum[1] / n, sum[2] / n];
    let t = (mean[0] + mean[1] + mean[2]) / 3.0;
    mean.map(|m| (t / m.max(1.0)).clamp(lo, hi) as f32)
}

fn capped_size(w: f32, h: f32, max_side: usize) -> (usize, usize) {
    let long = w.max(h);
    let s = if long > max_side as f32 {
        max_side as f32 / long
    } else {
        1.0
    };
    (
        (w * s).round().max(32.0) as usize,
        (h * s).round().max(32.0) as usize,
    )
}

/// Riquadro del contenuto: tutto ciò che differisce dal colore del bordo.
/// `None` se il rifilo toglierebbe meno del 2% dell'area.
fn content_bbox(g: &Gray, pad_frac: f32) -> Option<(usize, usize, usize, usize)> {
    let (w, h) = (g.w, g.h);
    if w < 32 || h < 32 {
        return None;
    }
    let mut border: Vec<u8> = Vec::new();
    for x in (0..w).step_by(2) {
        border.push(g.get(x, 0));
        border.push(g.get(x, h - 1));
    }
    for y in (0..h).step_by(2) {
        border.push(g.get(0, y));
        border.push(g.get(w - 1, y));
    }
    border.sort_unstable();
    let bg = border[border.len() / 2] as i32;
    let (mut minx, mut miny, mut maxx, mut maxy) = (w, h, 0usize, 0usize);
    for y in 0..h {
        let row = &g.data[y * w..(y + 1) * w];
        let first = row.iter().position(|&v| (v as i32 - bg).abs() > 18);
        if let Some(fx) = first {
            let lx = row.iter().rposition(|&v| (v as i32 - bg).abs() > 18).unwrap_or(fx);
            minx = minx.min(fx);
            maxx = maxx.max(lx);
            miny = miny.min(y);
            maxy = maxy.max(y);
        }
    }
    if maxx <= minx || maxy <= miny {
        return None;
    }
    let pad_x = ((maxx - minx) as f32 * pad_frac) as usize;
    let pad_y = ((maxy - miny) as f32 * pad_frac) as usize;
    let x0 = minx.saturating_sub(pad_x);
    let y0 = miny.saturating_sub(pad_y);
    let x1 = (maxx + pad_x + 1).min(w);
    let y1 = (maxy + pad_y + 1).min(h);
    if (x1 - x0) * (y1 - y0) > w * h * 98 / 100 {
        return None;
    }
    Some((x0, y0, x1, y1))
}

/// Taglia i margini uniformi attorno al contenuto.
pub fn trim_margins(img: &Rgb, pad_frac: f32) -> Rgb {
    match content_bbox(&Gray::from_rgb(img), pad_frac) {
        Some((x0, y0, x1, y1)) => img.crop(x0 as i32, y0 as i32, (x1 - x0) as i32, (y1 - y0) as i32),
        None => img.clone(),
    }
}

/// Adatta la pagina a un formato standard, centrando il contenuto su carta
/// bianca. È il comportamento dei veri scanner: A4 a 300 dpi = 2480×3508 px,
/// con il contenuto scalato per rientrare nei margini.
pub fn normalize_page_size(img: &Rgb, dpi: f32, format: &quality::PageFormat) -> Rgb {
    let dpi = dpi.max(50.0);
    let target_w = (format.width_mm / 25.4 * dpi).round() as usize;
    let target_h = (format.height_mm / 25.4 * dpi).round() as usize;
    if target_w < 32 || target_h < 32 {
        return img.clone();
    }
    // Margine del 2%: evita di tagliare il bordo del testo.
    let inner_w = (target_w as f32 * 0.96) as usize;
    let inner_h = (target_h as f32 * 0.96) as usize;
    let scale = (inner_w as f32 / img.w as f32)
        .min(inner_h as f32 / img.h as f32)
        .min(1.0);
    let new_w = ((img.w as f32 * scale).round() as usize).max(16);
    let new_h = ((img.h as f32 * scale).round() as usize).max(16);
    let resized = if new_w == img.w && new_h == img.h {
        img.clone()
    } else {
        scannio_core::image::resize_rgb_bilinear(img, new_w, new_h)
    };
    let mut canvas = Rgb::new(target_w, target_h, 255);
    let ox = (target_w - new_w) / 2;
    let oy = (target_h - new_h) / 2;
    for y in 0..new_h {
        let dst = ((oy + y) * target_w + ox) * 3;
        let src = y * new_w * 3;
        canvas.data[dst..dst + new_w * 3].copy_from_slice(&resized.data[src..src + new_w * 3]);
    }
    canvas
}

#[cfg(test)]
mod tests {
    use super::*;
    use scannio_core::image::Fill;

    fn synthetic_photo() -> Rgb {
        let mut page = Gray::new(600, 800, 240);
        for line in 0..30 {
            let y = 50 + line * 24;
            for yy in y..y + 9 {
                for x in 40..(40 + 380 + (line * 11) % 120) {
                    page.set(x, yy, 30);
                }
            }
        }
        let quad = scannio_core::geom::Quad::new(
            P::new(150.0, 40.0),
            P::new(650.0, 70.0),
            P::new(640.0, 560.0),
            P::new(110.0, 530.0),
        );
        let h = H::from_quad_to_quad(
            &[
                P::new(0.0, 0.0),
                P::new(600.0, 0.0),
                P::new(600.0, 800.0),
                P::new(0.0, 800.0),
            ],
            &quad.corners(),
        )
        .unwrap();
        let warped = scannio_core::image::warp_gray(&page, &h, 800, 600, Fill::Value(35));
        warped.to_rgb()
    }

    #[test]
    fn full_pipeline_produces_page() {
        let photo = synthetic_photo();
        let params = ProcessParams::default();
        let res = process_page(&photo, &params);
        assert!(res.image.w > 200 && res.image.h > 200);
        assert!(res.analysis.ink_ratio > 0.01);
        assert!(!res.analysis.blank);
    }

    #[test]
    fn geometry_matches_explicit_rotations() {
        // La mappa composta deve coincidere con rotate90 + rotate applicati
        // in sequenza: è la garanzia che il render unico sia esatto.
        let mut g = Gray::new(120, 80, 255);
        for y in 10..20 {
            for x in 15..90 {
                g.set(x, y, 0);
            }
        }
        let mut geo = Geo { m: H::identity(), w: 120.0, h: 80.0, warp: None };
        geo.rot90(1);
        geo.rotate(3.0);
        let composed = remap_gray(&g, geo.w.round() as usize, geo.h.round() as usize, 255, |x, y| geo.map(x, y));
        let explicit = scannio_core::image::rotate_gray(&rotate90_gray(&g, 1), 3.0, 255);
        let (w, h) = (composed.w.min(explicit.w), composed.h.min(explicit.h));
        let mut diff = 0usize;
        for y in 2..h - 2 {
            for x in 2..w - 2 {
                if (composed.get(x, y) as i32 - explicit.get(x, y) as i32).abs() > 160 {
                    diff += 1;
                }
            }
        }
        // Le tele differiscono al più di mezzo pixel (ceil vs round): solo
        // un errore di composizione produce differenze piene.
        assert!(diff < 20, "pixel diversi: {diff}");
    }

    #[test]
    fn bw_effect_is_binary() {
        let photo = synthetic_photo();
        let params = ProcessParams {
            effect: Effect::BlackAndWhite,
            auto_rotate: false,
            ..Default::default()
        };
        let res = process_page(&photo, &params);
        let gray = Gray::from_rgb(&res.image);
        let non_binary = gray.data.iter().filter(|&&v| v != 0 && v != 255).count();
        assert!(
            (non_binary as f32 / gray.data.len() as f32) < 0.02,
            "pixel non binari: {non_binary}"
        );
    }

    /// Libro sintetico fotografato dall'alto: due pagine di "caratteri" su
    /// una superficie che scende verso il dorso, camera stenopeica con focale
    /// `F`, un dito color pelle sul margine esterno sinistro.
    fn synthetic_book() -> Rgb {
        const F: f32 = 1500.0;
        let (iw, ih) = (1600usize, 1100usize);
        let (cx, cy) = (iw as f32 / 2.0, ih as f32 / 2.0);
        let mut img = Rgb::new(iw, ih, 60);
        let (pw, ph) = (560f32, 820f32);
        // Altezza lungo l'arco d dal dorso: la carta scende di 120 px negli
        // ultimi 240 (≈8% della distanza camera, come un libro vero).
        let z = |d: f32| if d < 240.0 { -120.0 * (1.0 - d / 240.0).powi(2) } else { 0.0 };
        // Ascissa orizzontale X(d) integrando il coseno della pendenza.
        let n = (pw * 2.0) as usize;
        let mut xh = vec![0f32; n + 1];
        for i in 1..=n {
            let (d0, d1) = ((i - 1) as f32 * 0.5, i as f32 * 0.5);
            let dz = z(d1) - z(d0);
            xh[i] = xh[i - 1] + (0.25 - dz * dz).max(0.0).sqrt();
        }
        let ink = |u: f32, v: f32| {
            // Righe di caratteri 7x11 con spazi, margini di 45 px.
            if u < 45.0 || u > pw - 45.0 || v < 60.0 || v > ph - 60.0 {
                return false;
            }
            let (row, vy) = ((v - 60.0) / 26.0, (v - 60.0) % 26.0);
            let cxl = (u - 45.0) % 11.0;
            vy < 11.0 && cxl < 7.0 && ((u - 45.0) / 11.0) as i32 % 7 != 6 && (row as i32) < 27
        };
        for side in [-1.0f32, 1.0] {
            for vi in 0..(ph * 2.0) as usize {
                let v = vi as f32 * 0.5;
                for di in 0..n {
                    let d = di as f32 * 0.5;
                    let u = if side < 0.0 { pw - d } else { d };
                    let x = cx + side * xh[di];
                    let y = cy - ph / 2.0 + v;
                    let s = F / (F - z(d));
                    let (px, py) = (cx + (x - cx) * s, cy + (y - cy) * s);
                    if px < 0.0 || py < 0.0 || px >= iw as f32 || py >= ih as f32 {
                        continue;
                    }
                    let shade = 235.0 - 90.0 * (1.0 - d / 60.0).max(0.0);
                    let c = if ink(u, v) { [25u8; 3] } else { [shade as u8; 3] };
                    img.set(px as usize, py as usize, c);
                }
            }
        }
        // Dito: macchia color pelle che entra dal bordo esterno sinistro.
        let left = cx - xh[n] ;
        for y in 520..600 {
            for x in (left as usize - 30)..(left as usize + 35) {
                img.set(x, y, [224, 172, 140]);
            }
        }
        img
    }

    /// Scarto quadratico medio dei centri dei caratteri dalla retta della
    /// propria riga: 0 = righe perfettamente dritte.
    fn line_waviness(img: &Rgb) -> f32 {
        let g = Gray::from_rgb(img);
        let bin = binarize::binarize_auto(&g, 0.03);
        let (_, comps) = binarize::label_components(&bin);
        let mut pts: Vec<(f32, f32)> = comps
            .iter()
            .filter(|c| (4..30).contains(&(c[3] - c[1])) && c[2] - c[0] < 20)
            .map(|c| ((c[0] + c[2]) as f32 / 2.0, (c[1] + c[3]) as f32 / 2.0))
            .collect();
        pts.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        let (mut err, mut n) = (0f32, 0f32);
        for row in pts.chunk_by(|a, b| (b.1 - a.1).abs() < 6.0) {
            if row.len() < 20 {
                continue;
            }
            let m = row.len() as f32;
            let (mx, my) = (row.iter().map(|p| p.0).sum::<f32>() / m, row.iter().map(|p| p.1).sum::<f32>() / m);
            let sxy: f32 = row.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
            let sxx: f32 = row.iter().map(|p| (p.0 - mx).powi(2)).sum::<f32>().max(1.0);
            let b = sxy / sxx;
            for p in row {
                err += (p.1 - my - b * (p.0 - mx)).powi(2);
                n += 1.0;
            }
        }
        (err / n.max(1.0)).sqrt()
    }

    /// Larghezza media dei caratteri nel 12% della pagina verso la piega,
    /// divisa per quella al centro: 1 = nessuna compressione residua.
    fn gutter_compression(img: &Rgb, gutter_right: bool) -> f32 {
        let bin = binarize::binarize_auto(&Gray::from_rgb(img), 0.03);
        let (_, comps) = binarize::label_components(&bin);
        let w = img.w as f32;
        let (mut inner, mut mid) = (Vec::new(), Vec::new());
        for c in comps.iter().filter(|c| (4..30).contains(&(c[3] - c[1])) && c[2] - c[0] < 20) {
            let x = (c[0] + c[2]) as f32 / 2.0 / w;
            let x = if gutter_right { x } else { 1.0 - x };
            let cw = (c[2] - c[0] + 1) as f32;
            if x > 0.80 {
                inner.push(cw);
            } else if (0.35..0.65).contains(&x) {
                mid.push(cw);
            }
        }
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;
        mean(&inner) / mean(&mid).max(1.0)
    }

    #[test]
    fn book_spread_is_split_dewarped_and_fingers_removed() {
        let photo = synthetic_book();
        let params = ProcessParams { auto_rotate: false, ..Default::default() };
        let pages = process_spread(&photo, &params, None);
        assert_eq!(pages.len(), 2, "attese due pagine");
        assert_eq!((pages[0].analysis.book_page, pages[1].analysis.book_page), (1, 2));
        let flat = process_spread(&photo, &ProcessParams { dewarp: false, ..params.clone() }, None);
        if let Some(dir) = std::env::var_os("SCANNIO_DEBUG_DIR") {
            let dir = std::path::Path::new(&dir);
            let ppm = |img: &Rgb| {
                let mut d = format!("P6 {} {} 255
", img.w, img.h).into_bytes();
                d.extend_from_slice(&img.data);
                d
            };
            let _ = std::fs::write(dir.join("book_in.ppm"), ppm(&photo));
            for (i, p) in pages.iter().enumerate() {
                let _ = std::fs::write(dir.join(format!("book_{i}.ppm")), ppm(&p.image));
            }
        }

        for (i, (p, f)) in pages.iter().zip(&flat).enumerate() {
            let (with, without) = (line_waviness(&p.image), line_waviness(&f.image));
            let (cw, cwo) = (gutter_compression(&p.image, i == 0), gutter_compression(&f.image, i == 0));
            eprintln!("pagina {i}: ondulazione {with:.2} (senza dewarp {without:.2}), larghezza vicino alla piega {cw:.2} (senza {cwo:.2})");
            assert!(with < without * 0.7, "righe ancora curve: {with} vs {without}");
            assert!(cw > cwo + 0.05 && cw > 0.85, "compressione vicino alla piega: {cw} vs {cwo}");
        }
        assert!(pages[0].analysis.fingers_removed, "dito non rimosso");
        let skin = pages[0]
            .image
            .data
            .chunks_exact(3)
            .filter(|c| book::is_skin([c[0] as f32, c[1] as f32, c[2] as f32]))
            .count();
        assert!(skin < 50, "pixel color pelle rimasti: {skin}");
    }

    #[test]
    fn page_size_normalization_pads_to_a4() {
        let img = Rgb::new(600, 700, 200);
        let a4 = quality::FORMATS
            .iter()
            .find(|f| f.name == "A4")
            .copied()
            .unwrap();
        let out = normalize_page_size(&img, 150.0, &a4);
        // A4 a 150 dpi: 210/25.4*150 = 1240, 297/25.4*150 = 1754
        assert!((out.w as i32 - 1240).abs() < 3, "w={}", out.w);
        assert!((out.h as i32 - 1754).abs() < 3, "h={}", out.h);
        // Bordo bianco e contenuto centrato.
        assert_eq!(out.get(2, 2), [255, 255, 255]);
    }
}
