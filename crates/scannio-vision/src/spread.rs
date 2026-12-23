//! Rilevamento ad alta precisione di un libro aperto (due pagine + piega curva).
//!
//! A differenza del vecchio `detect_spread` a singolo quadrilatero su soglia
//! globale, qui:
//! 1. si stima la regione complessiva del libro in modo robusto ai gradienti di
//!    illuminazione (es. una pagina più in ombra dell'altra);
//! 2. si traccia la **piega centrale** per fasce orizzontali con programmazione
//!    dinamica su una profondità di valle locale invariante alla pendenza di
//!    luce, ottenendo una curva `x_spine(y)` liscia;
//! 3. si tracciano **indipendentemente** i bordi esterno, superiore e inferiore
//!    della pagina sinistra e della pagina destra rispetto alla luminanza locale
//!    di ciascuna pagina, agganciandosi al salto direzionale sui gradienti
//!    dell'immagine senza testo (`dilate`): così si distingue la pagina bianca
//!    dal blocco pagine beige sottostante e si superano dita o ombre locali
//!    grazie al fit quadratico robusto (RANSAC + IRLS Huber);
//! 4. in fase di scatto si può rifinire l'intero contorno a risoluzione più
//!    alta (`refine_spread`) con precisione sub-pixel.

use rayon::prelude::*;
use scannio_core::geom::{Quad, P};
use scannio_core::image::{
    bilinear_gray, dilate, downscale_to, erode, gaussian_blur, median3, percentile, sobel, Gray,
};

use crate::detect::DetectConfig;
use crate::{binarize, illum};

/// Numero di punti campionati lungo ciascun lato curvo di una pagina.
pub const EDGE_SAMPLES: usize = 13;

/// Contorno di una singola pagina all'interno di uno spread.
#[derive(Clone, Debug)]
pub struct PageSpread {
    /// Vertici della pagina in senso orario `[tl, tr, br, bl]`.
    /// Per la pagina sinistra: `tr = spine_top`, `br = spine_bot`.
    /// Per la pagina destra: `tl = spine_top`, `bl = spine_bot`.
    pub quad: Quad,
    /// Polilinea del bordo superiore (da sinistra a destra).
    pub top: Vec<P>,
    /// Polilinea del bordo inferiore (da sinistra a destra).
    pub bottom: Vec<P>,
    /// Polilinea del bordo esterno (dall'alto al basso).
    pub outer: Vec<P>,
    /// Contorno chiuso completo in senso orario (per overlay live).
    pub contour: Vec<P>,
}

impl PageSpread {
    pub fn scale_by(&self, s: f32) -> Self {
        let sc = |p: P| P::new(p.x * s, p.y * s);
        let scv = |v: &[P]| v.iter().map(|&p| sc(p)).collect();
        Self {
            quad: Quad::new(sc(self.quad.tl), sc(self.quad.tr), sc(self.quad.br), sc(self.quad.bl)),
            top: scv(&self.top),
            bottom: scv(&self.bottom),
            outer: scv(&self.outer),
            contour: scv(&self.contour),
        }
    }

    pub fn lerp(&self, other: &Self, alpha: f32) -> Self {
        let lp = |a: P, b: P| a.lerp(b, alpha);
        let lv = |a: &[P], b: &[P]| -> Vec<P> {
            if a.len() == b.len() {
                a.iter().zip(b.iter()).map(|(&x, &y)| lp(x, y)).collect()
            } else {
                b.to_vec()
            }
        };
        Self {
            quad: Quad::new(
                lp(self.quad.tl, other.quad.tl),
                lp(self.quad.tr, other.quad.tr),
                lp(self.quad.br, other.quad.br),
                lp(self.quad.bl, other.quad.bl),
            ),
            top: lv(&self.top, &other.top),
            bottom: lv(&self.bottom, &other.bottom),
            outer: lv(&self.outer, &other.outer),
            contour: lv(&self.contour, &other.contour),
        }
    }

    /// Mappa Coons patch dal quadrato normalizzato `(u, v) in [0, 1]^2` alle
    /// coordinate immagine sorgente, rispettando tutti e quattro i bordi curvi
    /// (inclusa la piega centrale).
    /// `is_left`: `true` se `outer` è il lato sinistro e `spine` il lato destro;
    /// `false` se `spine` è il lato sinistro e `outer` il lato destro.
    pub fn coons_map(&self, spine: &[P], is_left: bool, u: f32, v: f32) -> P {
        let u = u.clamp(0.0, 1.0);
        let v = v.clamp(0.0, 1.0);
        let t = sample_polyline(&self.top, u);
        let b = sample_polyline(&self.bottom, u);
        let (l, r) = if is_left {
            (sample_polyline(&self.outer, v), sample_polyline(spine, v))
        } else {
            (sample_polyline(spine, v), sample_polyline(&self.outer, v))
        };
        let p00 = self.quad.tl;
        let p10 = self.quad.tr;
        let p01 = self.quad.bl;
        let p11 = self.quad.br;
        let bilinear = P::new(
            (1.0 - u) * (1.0 - v) * p00.x
                + u * (1.0 - v) * p10.x
                + (1.0 - u) * v * p01.x
                + u * v * p11.x,
            (1.0 - u) * (1.0 - v) * p00.y
                + u * (1.0 - v) * p10.y
                + (1.0 - u) * v * p01.y
                + u * v * p11.y,
        );
        P::new(
            (1.0 - v) * t.x + v * b.x + (1.0 - u) * l.x + u * r.x - bilinear.x,
            (1.0 - v) * t.y + v * b.y + (1.0 - u) * l.y + u * r.y - bilinear.y,
        )
    }

    /// Dimensioni stimate (larghezza, altezza) della pagina lungo i suoi bordi.
    pub fn size_estimate(&self, spine: &[P]) -> (f32, f32) {
        let w = 0.5 * (polyline_len(&self.top) + polyline_len(&self.bottom));
        let h = 0.5 * (polyline_len(&self.outer) + polyline_len(spine));
        (w, h)
    }
}

/// Risultato completo del rilevamento di un libro aperto.
#[derive(Clone, Debug)]
pub struct SpreadDetection {
    /// Quadrilatero esterno complessivo `[left.tl, right.tr, right.br, left.bl]`.
    pub quad: Quad,
    pub left: PageSpread,
    pub right: PageSpread,
    /// Polilinea della piega centrale dall'alto al basso.
    pub spine: Vec<P>,
    /// Punteggio composito `0..1`.
    pub confidence: f32,
}

impl SpreadDetection {
    pub fn scale_by(&self, s: f32) -> Self {
        let sc = |p: P| P::new(p.x * s, p.y * s);
        Self {
            quad: Quad::new(sc(self.quad.tl), sc(self.quad.tr), sc(self.quad.br), sc(self.quad.bl)),
            left: self.left.scale_by(s),
            right: self.right.scale_by(s),
            spine: self.spine.iter().map(|&p| sc(p)).collect(),
            confidence: self.confidence,
        }
    }

    /// Interpolazione temporale fluida per l'anteprima live.
    pub fn lerp(&self, other: &Self, alpha: f32) -> Self {
        let lp = |a: P, b: P| a.lerp(b, alpha);
        let spine = if self.spine.len() == other.spine.len() {
            self.spine.iter().zip(other.spine.iter()).map(|(&a, &b)| lp(a, b)).collect()
        } else {
            other.spine.clone()
        };
        Self {
            quad: Quad::new(
                lp(self.quad.tl, other.quad.tl),
                lp(self.quad.tr, other.quad.tr),
                lp(self.quad.br, other.quad.br),
                lp(self.quad.bl, other.quad.bl),
            ),
            left: self.left.lerp(&other.left, alpha),
            right: self.right.lerp(&other.right, alpha),
            spine,
            confidence: self.confidence + (other.confidence - self.confidence) * alpha,
        }
    }

    /// Spostamento massimo tra i 6 vertici principali (per decidere se
    /// stabilizzare o saltare subito al nuovo stato).
    pub fn max_vertex_delta(&self, other: &Self) -> f32 {
        let a = [
            self.left.quad.tl,
            self.left.quad.tr,
            self.right.quad.tr,
            self.right.quad.br,
            self.left.quad.br,
            self.left.quad.bl,
        ];
        let b = [
            other.left.quad.tl,
            other.left.quad.tr,
            other.right.quad.tr,
            other.right.quad.br,
            other.left.quad.br,
            other.left.quad.bl,
        ];
        a.iter().zip(b.iter()).map(|(p, q)| p.dist(*q)).fold(0.0f32, f32::max)
    }
}

/// Curva quadratica `v(u) = c0 + c1*t + c2*t^2` con `t = (u - u_mid) / u_half`.
#[derive(Clone, Copy, Debug)]
struct QuadCurve {
    u_mid: f32,
    u_half: f32,
    c0: f32,
    c1: f32,
    c2: f32,
}

impl QuadCurve {
    #[inline]
    fn eval(&self, u: f32) -> f32 {
        let t = (u - self.u_mid) / self.u_half.max(1e-3);
        self.c0 + self.c1 * t + self.c2 * t * t
    }
}

/// Rileva un libro aperto restituendo le due pagine indipendenti, i bordi curvi
/// e la piega centrale.
pub fn detect_spread_detailed(gray: &Gray, cfg: &DetectConfig) -> Option<SpreadDetection> {
    let (small, scale) = downscale_to(gray, cfg.max_side);
    let work = gaussian_blur(&median3(&small), 1.0);
    let (w, h) = (work.w, work.h);
    if w < 64 || h < 48 {
        return None;
    }

    // Immagine "solo carta" senza caratteri: chiusura morfologica (dilate +
    // erode) di raggio 3 su ~640 px per i bordi esterni (nessuna espansione),
    // e dilatazione pura di raggio 4 per la piega (cancella completamente i
    // blocchi di testo fitti preservando l'ombra larga della rilegatura).
    let dilated = dilate(&work, 3);
    let bg = erode(&dilated, 3);
    let white = percentile(&bg, 96.0) as f32;
    if white < 120.0 {
        return None;
    }
    let desk = estimate_desk_level(&bg);
    let (gx, gy) = sobel(&bg);

    // 1. Maschera grossolana del libro robusto ai gradienti di illuminazione.
    let coarse = find_coarse_book(&bg, &gx, &gy, desk, white, cfg, 1.05)?;

    // 2. Tracciamento della piega centrale con DP su valle locale invariante
    //    alla pendenza di luce.
    let spine_curve = track_spine(&dilated, &work, &coarse)?;

    // 3. Tracciamento indipendente dei bordi esterno, superiore e inferiore
    //    di pagina sinistra e pagina destra.
    let (left_outer, left_top, left_bot, left_score) =
        trace_page_edges(&bg, &gx, &gy, &coarse, &spine_curve, true, desk)?;
    let (right_outer, right_top, right_bot, right_score) =
        trace_page_edges(&bg, &gx, &gy, &coarse, &spine_curve, false, desk)?;

    // 4. Assemblaggio geometrico con aggancio condiviso su spine_top e spine_bot.
    let det_small = assemble_spread(
        w as f32,
        h as f32,
        &spine_curve,
        &left_outer,
        &left_top,
        &left_bot,
        &right_outer,
        &right_top,
        &right_bot,
        0.5 * (left_score + right_score),
        cfg,
    )?;

    Some(det_small.scale_by(1.0 / scale))
}

/// Rifinisce uno spread già rilevato su una versione a risoluzione più alta
/// (es. 1600 px) riagganciando ogni bordo al picco sub-pixel del gradiente.
pub fn refine_spread(gray: &Gray, spread: &SpreadDetection, max_side: usize) -> SpreadDetection {
    let (small, scale) = downscale_to(gray, max_side.min(1800));
    let work = gaussian_blur(&small, 0.9);
    let (w, h) = (work.w, work.h);
    if w < 120 || h < 90 {
        return spread.clone();
    }
    let r = ((w.max(h) as f32 / 220.0).round() as usize).clamp(3, 7);
    let dilated = dilate(&work, r);
    let bg = erode(&dilated, r);
    let (gx, gy) = sobel(&bg);

    let sp = spread.scale_by(scale);
    let tol = (w.max(h) as f32 * 0.014).clamp(6.0, 22.0);

    let refine_h_edge = |pts: &[P], dir_y: f32| -> Option<QuadCurve> {
        let mut snapped = Vec::with_capacity(pts.len());
        for &p in pts {
            if let Some(np) = snap_vertical_edge(&bg, &gy, w, h, p, dir_y, tol) {
                snapped.push((np.x, np.y));
            }
        }
        fit_robust_quad(&snapped, 0.06 * h as f32)
    };
    let refine_v_edge = |pts: &[P], dir_x: f32| -> Option<QuadCurve> {
        let mut snapped = Vec::with_capacity(pts.len());
        for &p in pts {
            if let Some(np) = snap_horizontal_edge(&bg, &gx, w, h, p, dir_x, tol) {
                snapped.push((np.y, np.x));
            }
        }
        fit_robust_quad(&snapped, 0.04 * w as f32)
    };

    // Rifinitura piega: cerca il minimo locale su bg (chiuso morfologicamente).
    let spine_pts: Vec<(f32, f32)> = sp
        .spine
        .iter()
        .filter_map(|&p| snap_spine_point(&bg, w, h, p, tol * 0.8))
        .map(|p| (p.y, p.x))
        .collect();
    let spine_curve = fit_robust_quad(&spine_pts, 0.03 * w as f32).or_else(|| {
        let orig: Vec<(f32, f32)> = sp.spine.iter().map(|p| (p.y, p.x)).collect();
        fit_robust_quad(&orig, 0.03 * w as f32)
    });

    let left_outer = refine_v_edge(&sp.left.outer, -1.0);
    let right_outer = refine_v_edge(&sp.right.outer, 1.0);
    let left_top = refine_h_edge(&sp.left.top, -1.0);
    let left_bot = refine_h_edge(&sp.left.bottom, 1.0);
    let right_top = refine_h_edge(&sp.right.top, -1.0);
    let right_bot = refine_h_edge(&sp.right.bottom, 1.0);

    let (
        Some(spine_curve),
        Some(left_outer),
        Some(right_outer),
        Some(left_top),
        Some(left_bot),
        Some(right_top),
        Some(right_bot),
    ) = (
        spine_curve,
        left_outer,
        right_outer,
        left_top,
        left_bot,
        right_top,
        right_bot,
    )
    else {
        return spread.clone();
    };

    let cfg = DetectConfig::default();
    match assemble_spread(
        w as f32,
        h as f32,
        &spine_curve,
        &left_outer,
        &left_top,
        &left_bot,
        &right_outer,
        &right_top,
        &right_bot,
        spread.confidence,
        &cfg,
    ) {
        Some(refined) => {
            let out = refined.scale_by(1.0 / scale);
            // Guardia di sicurezza: la rifinitura non deve spostare i vertici
            // in modo anomalo.
            let max_shift = spread.max_vertex_delta(&out);
            let limit = gray.w.max(gray.h) as f32 * 0.04;
            if max_shift <= limit {
                out
            } else {
                spread.clone()
            }
        }
        None => spread.clone(),
    }
}

// ---------------------------------------------------------------------------
// 1. Maschera grossolana robusta all'illuminazione
// ---------------------------------------------------------------------------

struct CoarseBook {
    mask: Vec<bool>,
    w: usize,
    h: usize,
    bx0: usize,
    by0: usize,
    bx1: usize,
    by1: usize,
    /// Per ogni riga `y`, `(x_min, x_max)` della maschera (o None).
    row_span: Vec<Option<(usize, usize)>>,
}

fn estimate_desk_level(bg: &Gray) -> f32 {
    let (w, h) = (bg.w, bg.h);
    let bx = (w / 24).max(4);
    let by = (h / 24).max(4);
    let mut vals = Vec::with_capacity((w * by + h * bx) * 2);
    for y in 0..h {
        let on_tb = y < by || y >= h - by;
        for x in 0..w {
            if on_tb || x < bx || x >= w - bx {
                let v = bg.data[y * w + x];
                if v < 225 {
                    vals.push(v as f32);
                }
            }
        }
    }
    if vals.is_empty() {
        return percentile(bg, 15.0) as f32;
    }
    let k = vals.len() / 2;
    *vals.select_nth_unstable_by(k, |a, b| a.partial_cmp(b).unwrap()).1
}

/// Rilevamento stabile di una **singola pagina** (foglio o copertina) tramite
/// tracciamento direzionale dei 4 bordi dall'interno carta verso l'esterno.
/// Evita che riflessi sul tavolo in legno o linee di Hough facciano saltare
/// i lati tra fotogrammi consecutivi.
pub fn detect_single_page_quad(work: &Gray, cfg: &DetectConfig) -> Option<Quad> {
    let (w, h) = (work.w, work.h);
    if w < 64 || h < 48 {
        return None;
    }
    let bg = erode(&dilate(work, 3), 3);
    let white = percentile(&bg, 96.0) as f32;
    if white < 120.0 {
        return None;
    }
    let desk = estimate_desk_level(&bg);
    let (gx, gy) = sobel(&bg);

    let c = find_coarse_book(&bg, &gx, &gy, desk, white, cfg, 0.35)?;
    let bw = (c.bx1 - c.bx0) as f32;
    let bh = (c.by1 - c.by0) as f32;
    if bw < 24.0 || bh < 24.0 {
        return None;
    }

    let n_scan = 17usize;
    let mut left_pts = Vec::with_capacity(n_scan);
    let mut right_pts = Vec::with_capacity(n_scan);
    for k in 0..n_scan {
        let frac = 0.08 + 0.84 * (k as f32 / (n_scan - 1) as f32);
        let y = (c.by0 as f32 + frac * bh).round().clamp(3.0, h as f32 - 4.0) as usize;
        let (ml, mr) = c.row_span[y].unwrap_or((c.bx0, c.bx1));
        let span_w = (mr - ml) as f32;
        if span_w < 20.0 {
            continue;
        }
        let cx = 0.5 * (ml + mr) as f32;
        let p_local = sample_row_paper(&bg, y, ml as f32, mr as f32);
        let l_end = (ml as f32 - 0.12 * span_w).max(3.0);
        let r_end = (mr as f32 + 0.12 * span_w).min(w as f32 - 4.0);
        let lx = walk_outer_x(&bg, &gx, y, cx, l_end, -1.0, p_local, desk).unwrap_or(ml as f32);
        let rx = walk_outer_x(&bg, &gx, y, cx, r_end, 1.0, p_local, desk).unwrap_or(mr as f32);
        left_pts.push((y as f32, lx));
        right_pts.push((y as f32, rx));
    }

    // Fit lineare robusto (c2 = 0) per una pagina singola piatta/copertina.
    let left_line = fit_robust_quad(&left_pts, 0.0)?;
    let right_line = fit_robust_quad(&right_pts, 0.0)?;

    let y_mid = 0.5 * (c.by0 + c.by1) as f32;
    let xl_mid = left_line.eval(y_mid);
    let xr_mid = right_line.eval(y_mid);
    let pw = xr_mid - xl_mid;
    if pw < 20.0 {
        return None;
    }

    let mut top_pts = Vec::with_capacity(n_scan);
    let mut bot_pts = Vec::with_capacity(n_scan);
    for k in 0..n_scan {
        let frac = 0.08 + 0.84 * (k as f32 / (n_scan - 1) as f32);
        let x = (xl_mid + frac * pw).round().clamp(3.0, w as f32 - 4.0) as usize;
        let (mut yt_m, mut yb_m) = (c.by0, c.by1);
        let mut found = false;
        for y in c.by0..=c.by1 {
            if c.mask[y * w + x] {
                if !found {
                    yt_m = y;
                    found = true;
                }
                yb_m = y;
            }
        }
        if !found || yb_m <= yt_m + 16 {
            continue;
        }
        let col_paper = sample_col_paper(&bg, x, yt_m, yb_m);
        let col_mid = 0.5 * (yt_m + yb_m) as f32;
        let col_h = (yb_m - yt_m) as f32;
        let t_lim = (yt_m as f32 - 0.12 * col_h).max(3.0);
        let b_lim = (yb_m as f32 + 0.12 * col_h).min(h as f32 - 4.0);
        let ty = walk_outer_y(&bg, &gy, x, col_mid, t_lim, -1.0, col_paper, desk).unwrap_or(yt_m as f32);
        let by = walk_outer_y(&bg, &gy, x, col_mid, b_lim, 1.0, col_paper, desk).unwrap_or(yb_m as f32);
        top_pts.push((x as f32, ty));
        bot_pts.push((x as f32, by));
    }

    let top_line = fit_robust_quad(&top_pts, 0.0)?;
    let bot_line = fit_robust_quad(&bot_pts, 0.0)?;

    let clamp = |p: P| P::new(p.x.clamp(0.0, w as f32 - 1.0), p.y.clamp(0.0, h as f32 - 1.0));
    let ix_vh = |v: &QuadCurve, hc: &QuadCurve, y0: f32| -> P {
        let mut y = y0;
        let mut x = v.eval(y);
        for _ in 0..5 {
            x = v.eval(y);
            y = hc.eval(x);
        }
        clamp(P::new(x, y))
    };

    let q = Quad::new(
        ix_vh(&left_line, &top_line, c.by0 as f32),
        ix_vh(&right_line, &top_line, c.by0 as f32),
        ix_vh(&right_line, &bot_line, c.by1 as f32),
        ix_vh(&left_line, &bot_line, c.by1 as f32),
    );
    if q.is_convex() {
        Some(q)
    } else {
        None
    }
}

fn find_coarse_book(
    bg: &Gray,
    gx: &[f32],
    gy: &[f32],
    desk: f32,
    white: f32,
    cfg: &DetectConfig,
    min_aspect: f32,
) -> Option<CoarseBook> {
    let otsu = scannio_core::image::otsu_threshold(bg) as f32;
    let lo = (desk + 0.22 * (white - desk)).clamp(30.0, (white - 18.0).max(31.0));
    let hi = (white - 14.0).max(lo + 4.0);
    let mut thrs: Vec<f32> = (0..7).map(|i| lo + (hi - lo) * i as f32 / 6.0).collect();
    if otsu >= 25.0 && otsu <= white - 8.0 {
        thrs.push(otsu);
    }

    thrs.into_par_iter()
        .filter_map(|thr| {
            let coarse = largest_bright_component(bg, thr, cfg, min_aspect)?;
            let score = score_coarse_book(&coarse, bg, gx, gy, desk, white);
            if score > 0.0 {
                Some((score, coarse))
            } else {
                None
            }
        })
        .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap())
        .map(|(_, c)| c)
}

fn largest_bright_component(
    bg: &Gray,
    thr: f32,
    cfg: &DetectConfig,
    min_aspect: f32,
) -> Option<CoarseBook> {
    let (w, h) = (bg.w, bg.h);
    let mut seen = vec![false; w * h];
    let mut queue = Vec::with_capacity(w * h / 4);
    let mut best_pixels: Vec<usize> = Vec::new();
    let mut best_box = (0usize, 0usize, 0usize, 0usize);

    for start in 0..w * h {
        if seen[start] || (bg.data[start] as f32) < thr {
            continue;
        }
        queue.clear();
        queue.push(start);
        seen[start] = true;
        let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
        let mut head = 0;
        while head < queue.len() {
            let idx = queue[head];
            head += 1;
            let x = idx % w;
            let y = idx / w;
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
            // 4-connessione: più veloce e evita ponti diagonali di 1 px.
            if x > 0 {
                let j = idx - 1;
                if !seen[j] && (bg.data[j] as f32) >= thr {
                    seen[j] = true;
                    queue.push(j);
                }
            }
            if x + 1 < w {
                let j = idx + 1;
                if !seen[j] && (bg.data[j] as f32) >= thr {
                    seen[j] = true;
                    queue.push(j);
                }
            }
            if y > 0 {
                let j = idx - w;
                if !seen[j] && (bg.data[j] as f32) >= thr {
                    seen[j] = true;
                    queue.push(j);
                }
            }
            if y + 1 < h {
                let j = idx + w;
                if !seen[j] && (bg.data[j] as f32) >= thr {
                    seen[j] = true;
                    queue.push(j);
                }
            }
        }
        if queue.len() > best_pixels.len() {
            best_pixels = queue.clone();
            best_box = (x0, y0, x1, y1);
        }
    }

    let area_frac = best_pixels.len() as f32 / (w * h) as f32;
    if area_frac < cfg.min_area_frac.max(0.08) || area_frac > cfg.max_area_frac {
        return None;
    }
    let (bx0, by0, bx1, by1) = best_box;
    let bw = (bx1 - bx0 + 1) as f32;
    let bh = (by1 - by0 + 1) as f32;
    if bw < w as f32 * 0.20 || bh < h as f32 * 0.25 {
        return None;
    }
    if bw / bh < min_aspect {
        return None;
    }
    let fill = best_pixels.len() as f32 / (bw * bh).max(1.0);
    if fill < 0.45 {
        return None;
    }

    let mut mask = vec![false; w * h];
    let mut row_span: Vec<Option<(usize, usize)>> = vec![None; h];
    for &idx in &best_pixels {
        mask[idx] = true;
        let x = idx % w;
        let y = idx / w;
        row_span[y] = Some(match row_span[y] {
            Some((a, b)) => (a.min(x), b.max(x)),
            None => (x, x),
        });
    }

    Some(CoarseBook {
        mask,
        w,
        h,
        bx0,
        by0,
        bx1,
        by1,
        row_span,
    })
}

/// Punteggio della maschera grossolana: premia bordi con forte salto verso
/// l'esterno e penalizza soglie troppo alte che tagliano dentro una pagina in
/// ombra (dove appena fuori dal contorno c'è ancora carta chiara senza salto).
fn score_coarse_book(
    c: &CoarseBook,
    bg: &Gray,
    gx: &[f32],
    gy: &[f32],
    desk: f32,
    white: f32,
) -> f32 {
    let (w, h) = (c.w, c.h);
    let step = 4usize;
    let off = 4i32;
    let mut good = 0.0f32;
    let mut total = 0.0f32;
    let mut clipped_pen = 0.0f32;
    let paper_like = desk + 0.42 * (white - desk);

    // Lati sinistro e destro.
    for y in (c.by0 + 6..c.by1.saturating_sub(6)).step_by(step) {
        let Some((xl, xr)) = c.row_span[y] else {
            continue;
        };
        for (x, dir) in [(xl, -1i32), (xr, 1i32)] {
            let xi = x as i32;
            let xin = (xi - dir * off).clamp(0, w as i32 - 1) as usize;
            let xout = xi + dir * off;
            if xout < 0 || xout >= w as i32 {
                continue;
            }
            total += 1.0;
            let vin = bg.data[y * w + xin] as f32;
            let vout = bg.data[y * w + xout as usize] as f32;
            let diff = vin - vout;
            let grad = -dir as f32 * gx[y * w + x];
            if diff > 14.0 && grad > 12.0 {
                good += (diff / 45.0).clamp(0.4, 1.2);
            } else if vout > paper_like && diff < 18.0 {
                // Soglia troppo alta: stiamo tagliando dentro carta illuminata meno!
                clipped_pen += 1.0;
            }
        }
    }

    // Lati alto e basso.
    for x in (c.bx0 + 6..c.bx1.saturating_sub(6)).step_by(step) {
        let mut yt = None;
        let mut yb = None;
        for y in c.by0..=c.by1 {
            if c.mask[y * w + x] {
                if yt.is_none() {
                    yt = Some(y);
                }
                yb = Some(y);
            }
        }
        let (Some(yt), Some(yb)) = (yt, yb) else {
            continue;
        };
        for (y, dir) in [(yt, -1i32), (yb, 1i32)] {
            let yi = y as i32;
            let yin = (yi - dir * off).clamp(0, h as i32 - 1) as usize;
            let yout = yi + dir * off;
            if yout < 0 || yout >= h as i32 {
                continue;
            }
            total += 1.0;
            let vin = bg.data[yin * w + x] as f32;
            let vout = bg.data[yout as usize * w + x] as f32;
            let diff = vin - vout;
            let grad = -dir as f32 * gy[y * w + x];
            if diff > 14.0 && grad > 12.0 {
                good += (diff / 45.0).clamp(0.4, 1.2);
            } else if vout > paper_like && diff < 18.0 {
                clipped_pen += 1.0;
            }
        }
    }

    if total < 16.0 {
        return 0.0;
    }
    let bw = (c.bx1 - c.bx0 + 1) as f32;
    let bh = (c.by1 - c.by0 + 1) as f32;
    let area_bonus = ((bw * bh) / (w * h) as f32).clamp(0.1, 0.85) * 0.25;
    (good / total) - 0.65 * (clipped_pen / total) + area_bonus
}

// ---------------------------------------------------------------------------
// 2. Tracciamento della piega centrale curva (programmazione dinamica)
// ---------------------------------------------------------------------------

fn track_spine(bg: &Gray, work: &Gray, c: &CoarseBook) -> Option<QuadCurve> {
    let (w, _h) = (bg.w, bg.h);
    let bw = (c.bx1 - c.bx0) as f32;
    let bh = (c.by1 - c.by0) as f32;
    if bw < 60.0 || bh < 40.0 {
        return None;
    }

    let n_strips = 21usize;
    let y_start = c.by0 as f32 + 0.06 * bh;
    let y_end = c.by1 as f32 - 0.06 * bh;
    let strip_h = ((y_end - y_start) / n_strips as f32).max(2.0);
    let r_near = (bw * 0.035).round().max(4.0) as usize;
    let r_far = (bw * 0.16).round().max(14.0) as usize;

    let x_lo = (c.bx0 as f32 + 0.30 * bw).round() as usize;
    let x_hi = (c.bx0 as f32 + 0.70 * bw).round().min(w as f32 - 2.0) as usize;
    if x_hi <= x_lo + 8 {
        return None;
    }
    let span = x_hi - x_lo + 1;
    let mid_x = 0.5 * (c.bx0 + c.bx1) as f32;

    // Calcola la profondità di valle locale per ciascuna fascia e ciascuna x.
    let mut ys = Vec::with_capacity(n_strips);
    let mut valleys = vec![vec![0.0f32; span]; n_strips];
    for k in 0..n_strips {
        let yc = y_start + (k as f32 + 0.5) * (y_end - y_start) / n_strips as f32;
        ys.push(yc);
        let ya = (yc - strip_h * 0.6).round().max(c.by0 as f32) as usize;
        let yb = (yc + strip_h * 0.6).round().min(c.by1 as f32) as usize;
        if yb <= ya {
            continue;
        }
        let mut prof = vec![0.0f32; w];
        let x0 = x_lo.saturating_sub(r_far);
        let x1 = (x_hi + r_far).min(w - 1);
        for x in x0..=x1 {
            let mut acc = 0u32;
            for y in ya..=yb {
                acc += bg.data[y * w + x] as u32;
            }
            prof[x] = acc as f32 / (yb - ya + 1) as f32;
        }
        // Media mobile leggera per eliminare il rumore di 1 px.
        let mut sm = prof.clone();
        for x in (x0 + 2)..=x1.saturating_sub(2) {
            sm[x] = (prof[x - 2] + 2.0 * prof[x - 1] + 3.0 * prof[x] + 2.0 * prof[x + 1] + prof[x + 2])
                / 9.0;
        }
        for i in 0..span {
            let x = x_lo + i;
            let l0 = x.saturating_sub(r_far).max(c.bx0);
            let l1 = x.saturating_sub(r_near).max(l0);
            let r0 = (x + r_near).min(c.bx1);
            let r1 = (x + r_far).min(c.bx1);
            let l_ref = slice_percentile(&sm[l0..=l1], 0.75);
            let r_ref = slice_percentile(&sm[r0..=r1], 0.75);
            // Minimo dei due lati: invariante ai gradienti di luce sx->dx!
            valleys[k][i] = (l_ref.min(r_ref) - sm[x]).max(0.0);
        }
    }

    // Viterbi DP lungo le 21 fasce.
    let max_step = ((bw * 0.035).round() as usize).clamp(3, 18);
    let mut dp = vec![vec![f32::INFINITY; span]; n_strips];
    let mut prev = vec![vec![0usize; span]; n_strips];
    for i in 0..span {
        let x = (x_lo + i) as f32;
        dp[0][i] = -valleys[0][i] + 0.002 * (x - mid_x).powi(2);
    }
    for k in 1..n_strips {
        for i in 0..span {
            let x = (x_lo + i) as f32;
            let node = -valleys[k][i] + 0.002 * (x - mid_x).powi(2);
            let j0 = i.saturating_sub(max_step);
            let j1 = (i + max_step).min(span - 1);
            let mut best_cost = f32::INFINITY;
            let mut best_j = i;
            for j in j0..=j1 {
                let dx = i as f32 - j as f32;
                let cost = dp[k - 1][j] + 0.35 * dx * dx;
                if cost < best_cost {
                    best_cost = cost;
                    best_j = j;
                }
            }
            dp[k][i] = best_cost + node;
            prev[k][i] = best_j;
        }
    }

    let mut cur = (0..span)
        .min_by(|&a, &b| dp[n_strips - 1][a].partial_cmp(&dp[n_strips - 1][b]).unwrap())?;
    let mut path_x = vec![0.0f32; n_strips];
    let mut depth_sum = 0.0f32;
    for k in (0..n_strips).rev() {
        path_x[k] = (x_lo + cur) as f32;
        depth_sum += valleys[k][cur];
        if k > 0 {
            cur = prev[k][cur];
        }
    }
    let avg_depth = depth_sum / n_strips as f32;

    if avg_depth >= 3.5 {
        let pts: Vec<(f32, f32)> = ys.into_iter().zip(path_x).collect();
        return fit_robust_quad(&pts, 0.035 * bw);
    }

    // Fallback per libro perfettamente piatto senza ombra di piega: cerca la
    // fascia senza inchiostro vicino al centro (ancorata al centro geometrico
    // così una pagina bianca a fianco di una piena non sposta la piega).
    let crop_w = c.bx1 - c.bx0 + 1;
    let crop_h = c.by1 - c.by0 + 1;
    let sub = work.crop(c.bx0 as i32, c.by0 as i32, crop_w as i32, crop_h as i32);
    let bin = binarize::binarize_auto(&illum::flatten(&sub, 1.0), 0.03);
    let (sy0, sy1) = (crop_h / 10, crop_h - crop_h / 10);
    let (slo, shi) = ((crop_w as f32 * 0.40) as usize, (crop_w as f32 * 0.60) as usize);
    let limit = ((sy1 - sy0) as f32 * 0.01) as u32;
    let center_local = crop_w as f32 * 0.5;
    let min_run = ((crop_w as f32 * 0.015).ceil() as usize).max(3);
    let (mut best_x, mut run_start, mut best_score) = (None, None, f32::NEG_INFINITY);
    for x in slo..=shi {
        let ink = if x < shi {
            (sy0..sy1).filter(|&y| bin.data[y * crop_w + x] == 0).count() as u32
        } else {
            u32::MAX
        };
        match (ink <= limit, run_start) {
            (true, None) => run_start = Some(x),
            (false, Some(s)) => {
                let run = x - s;
                if run >= min_run {
                    // Se la fascia è molto larga (una pagina è quasi bianca),
                    // scegli il punto dentro la fascia più vicino al centro.
                    let cx = center_local.clamp(s as f32, x as f32);
                    let score = run as f32 - 2.0 * (cx - center_local).abs();
                    if score > best_score {
                        best_score = score;
                        best_x = Some(c.bx0 as f32 + cx);
                    }
                }
                run_start = None;
            }
            _ => {}
        }
    }
    let best_x = best_x?;
    Some(QuadCurve {
        u_mid: 0.5 * (c.by0 + c.by1) as f32,
        u_half: 0.5 * bh,
        c0: best_x,
        c1: 0.0,
        c2: 0.0,
    })
}

// ---------------------------------------------------------------------------
// 3. Tracciamento indipendente dei bordi di ciascuna pagina
// ---------------------------------------------------------------------------

fn trace_page_edges(
    bg: &Gray,
    gx: &[f32],
    gy: &[f32],
    c: &CoarseBook,
    spine: &QuadCurve,
    is_left: bool,
    desk: f32,
) -> Option<(QuadCurve, QuadCurve, QuadCurve, f32)> {
    let (w, h) = (bg.w, bg.h);
    let bh = (c.by1 - c.by0) as f32;
    let dir_x = if is_left { -1.0f32 } else { 1.0f32 };

    // A) Bordo esterno verticale (17 scanline orizzontali dal 8% al 92% di bh).
    let n_scan = 17usize;
    let mut outer_pts: Vec<(f32, f32)> = Vec::with_capacity(n_scan);
    let mut outer_hits = 0usize;
    for k in 0..n_scan {
        let frac = 0.08 + 0.84 * (k as f32 / (n_scan - 1) as f32);
        let y = (c.by0 as f32 + frac * bh).round().clamp(3.0, h as f32 - 4.0) as usize;
        let xs = spine.eval(y as f32);
        let xm = match c.row_span[y] {
            Some((ml, mr)) => {
                if is_left {
                    ml as f32
                } else {
                    mr as f32
                }
            }
            None => {
                if is_left {
                    c.bx0 as f32
                } else {
                    c.bx1 as f32
                }
            }
        };
        let page_w = (xm - xs).abs();
        if page_w < 20.0 {
            continue;
        }
        // Luminanza locale della pagina su QUESTA riga.
        let p_local = sample_row_paper(bg, y, xs, xm);
        let start_x = xs + dir_x * (0.40 * page_w);
        let end_x = (xm + dir_x * (0.14 * page_w)).clamp(3.0, w as f32 - 4.0);
        if let Some(ex) = walk_outer_x(bg, gx, y, start_x, end_x, dir_x, p_local, desk) {
            outer_pts.push((y as f32, ex));
            outer_hits += 1;
        } else {
            outer_pts.push((y as f32, xm));
        }
    }
    let outer_curve = fit_robust_quad(&outer_pts, 0.04 * (c.bx1 - c.bx0) as f32)?;

    // B) Bordi superiore e inferiore (17 scanline verticali tra piega e bordo esterno).
    let y_mid = 0.5 * (c.by0 + c.by1) as f32;
    let x_spine_mid = spine.eval(y_mid);
    let x_outer_mid = outer_curve.eval(y_mid);
    let page_w_mid = (x_outer_mid - x_spine_mid).abs();
    if page_w_mid < 20.0 {
        return None;
    }

    let mut top_pts: Vec<(f32, f32)> = Vec::with_capacity(n_scan);
    let mut bot_pts: Vec<(f32, f32)> = Vec::with_capacity(n_scan);
    let mut top_hits = 0usize;
    let mut bot_hits = 0usize;

    for k in 0..n_scan {
        let frac = 0.08 + 0.84 * (k as f32 / (n_scan - 1) as f32);
        let x = (x_spine_mid + dir_x * frac * page_w_mid)
            .round()
            .clamp(3.0, w as f32 - 4.0) as usize;
        // Estremi verticali della maschera su questa colonna.
        let (mut yt_m, mut yb_m) = (c.by0, c.by1);
        let mut found = false;
        for y in c.by0..=c.by1 {
            if c.mask[y * w + x] {
                if !found {
                    yt_m = y;
                    found = true;
                }
                yb_m = y;
            }
        }
        if !found || yb_m <= yt_m + 16 {
            continue;
        }
        let col_paper = sample_col_paper(bg, x, yt_m, yb_m);
        let col_mid = 0.5 * (yt_m + yb_m) as f32;
        let col_h = (yb_m - yt_m) as f32;

        // Cammina verso l'alto dal centro pagina.
        let y_top_limit = (yt_m as f32 - 0.14 * col_h).max(3.0);
        if let Some(ey) = walk_outer_y(bg, gy, x, col_mid - 0.15 * col_h, y_top_limit, -1.0, col_paper, desk)
        {
            top_pts.push((x as f32, ey));
            top_hits += 1;
        } else {
            top_pts.push((x as f32, yt_m as f32));
        }

        // Cammina verso il basso dal centro pagina.
        let y_bot_limit = (yb_m as f32 + 0.14 * col_h).min(h as f32 - 4.0);
        if let Some(ey) = walk_outer_y(bg, gy, x, col_mid + 0.15 * col_h, y_bot_limit, 1.0, col_paper, desk)
        {
            bot_pts.push((x as f32, ey));
            bot_hits += 1;
        } else {
            bot_pts.push((x as f32, yb_m as f32));
        }
    }

    let max_curv_y = 0.05 * bh;
    let top_curve = fit_robust_quad(&top_pts, max_curv_y)?;
    let bot_curve = fit_robust_quad(&bot_pts, max_curv_y)?;

    let support = (outer_hits + top_hits + bot_hits) as f32 / (3 * n_scan) as f32;
    Some((outer_curve, top_curve, bot_curve, support))
}

fn sample_row_paper(bg: &Gray, y: usize, x_spine: f32, x_outer: f32) -> f32 {
    let w = bg.w;
    let a = x_spine.lerp_f32(x_outer, 0.22);
    let b = x_spine.lerp_f32(x_outer, 0.78);
    let (x0, x1) = (
        a.min(b).round().clamp(0.0, (w - 1) as f32) as usize,
        a.max(b).round().clamp(0.0, (w - 1) as f32) as usize,
    );
    let mut vals: Vec<f32> = (x0..=x1).step_by(2).map(|x| bg.data[y * w + x] as f32).collect();
    if vals.is_empty() {
        return 220.0;
    }
    let k = (vals.len() * 3 / 4).min(vals.len() - 1);
    *vals.select_nth_unstable_by(k, |u, v| u.partial_cmp(v).unwrap()).1
}

fn sample_col_paper(bg: &Gray, x: usize, y0: usize, y1: usize) -> f32 {
    let w = bg.w;
    let h_span = y1 - y0;
    let ya = y0 + h_span / 5;
    let yb = y1 - h_span / 5;
    let mut vals: Vec<f32> = (ya..=yb).step_by(2).map(|y| bg.data[y * w + x] as f32).collect();
    if vals.is_empty() {
        return 220.0;
    }
    let k = (vals.len() * 3 / 4).min(vals.len() - 1);
    *vals.select_nth_unstable_by(k, |u, v| u.partial_cmp(v).unwrap()).1
}

/// Cammina da dentro la pagina verso l'esterno lungo una riga `y`, cercando il
/// primo salto netto e sostenuto da carta chiara (`>= p_local - tol`) verso
/// blocco pagine / scrivania, poi rifinisce sul picco sub-pixel di `gx`.
fn walk_outer_x(
    bg: &Gray,
    gx: &[f32],
    y: usize,
    start_x: f32,
    end_x: f32,
    dir: f32,
    p_local: f32,
    desk: f32,
) -> Option<f32> {
    let w = bg.w;
    let step = dir.signum() as i32;
    let x_start = start_x.round().clamp(4.0, (w - 5) as f32) as i32;
    let x_end = end_x.round().clamp(4.0, (w - 5) as f32) as i32;
    let min_drop = (0.14 * (p_local - desk)).clamp(14.0, 32.0);
    let paper_floor = (p_local - 28.0).max(desk + 18.0);
    let d_in = 3i32;
    let d_out = 4i32;
    let d_far = 9i32;

    let mut x = x_start;
    let mut best_x: Option<f32> = None;
    let mut best_score = 0.0f32;
    let mut triggered = false;
    let mut window_left = 0i32;

    while (step > 0 && x <= x_end) || (step < 0 && x >= x_end) {
        let xin = (x - step * d_in).clamp(0, w as i32 - 1) as usize;
        let xout = (x + step * d_out).clamp(0, w as i32 - 1) as usize;
        let xfar = (x + step * d_far).clamp(0, w as i32 - 1) as usize;
        let vin = bg.data[y * w + xin] as f32;
        let vout = bg.data[y * w + xout] as f32;
        let vfar = bg.data[y * w + xfar] as f32;
        let g = -dir * gx[y * w + x as usize];
        let drop = vin - vout;
        let far_drop = vin - vfar;

        if vin >= paper_floor && drop >= min_drop && far_drop >= min_drop * 0.75 && g > 10.0 {
            let score = g + 0.8 * drop;
            if !triggered {
                triggered = true;
                window_left = 6;
            }
            if score > best_score {
                best_score = score;
                best_x = Some(subpixel_peak_x(gx, w, y, x as usize, dir));
            }
        }
        if triggered {
            window_left -= 1;
            if window_left <= 0 {
                break;
            }
        }
        x += step;
    }
    best_x
}

/// Cammina da dentro la pagina verso l'alto (`dir = -1`) o verso il basso
/// (`dir = +1`) lungo una colonna `x`, cercando il primo salto netto e
/// sostenuto da carta chiara verso scrivania.
fn walk_outer_y(
    bg: &Gray,
    gy: &[f32],
    x: usize,
    start_y: f32,
    end_y: f32,
    dir: f32,
    p_local: f32,
    desk: f32,
) -> Option<f32> {
    let (w, h) = (bg.w, bg.h);
    let step = dir.signum() as i32;
    let y_start = start_y.round().clamp(4.0, (h - 5) as f32) as i32;
    let y_end = end_y.round().clamp(4.0, (h - 5) as f32) as i32;
    let min_drop = (0.14 * (p_local - desk)).clamp(14.0, 32.0);
    let paper_floor = (p_local - 30.0).max(desk + 18.0);
    let d_in = 3i32;
    let d_out = 4i32;
    let d_far = 9i32;

    let mut y = y_start;
    let mut best_y: Option<f32> = None;
    let mut best_score = 0.0f32;
    let mut triggered = false;
    let mut window_left = 0i32;

    while (step > 0 && y <= y_end) || (step < 0 && y >= y_end) {
        let yin = (y - step * d_in).clamp(0, h as i32 - 1) as usize;
        let yout = (y + step * d_out).clamp(0, h as i32 - 1) as usize;
        let yfar = (y + step * d_far).clamp(0, h as i32 - 1) as usize;
        let vin = bg.data[yin * w + x] as f32;
        let vout = bg.data[yout * w + x] as f32;
        let vfar = bg.data[yfar * w + x] as f32;
        let g = -dir * gy[y as usize * w + x];
        let drop = vin - vout;
        let far_drop = vin - vfar;

        if vin >= paper_floor && drop >= min_drop && far_drop >= min_drop * 0.75 && g > 10.0 {
            let score = g + 0.8 * drop;
            if !triggered {
                triggered = true;
                window_left = 6;
            }
            if score > best_score {
                best_score = score;
                best_y = Some(subpixel_peak_y(gy, w, h, x, y as usize, dir));
            }
        }
        if triggered {
            window_left -= 1;
            if window_left <= 0 {
                break;
            }
        }
        y += step;
    }
    best_y
}

#[inline]
fn subpixel_peak_x(gx: &[f32], w: usize, y: usize, x: usize, dir: f32) -> f32 {
    if x == 0 || x + 1 >= w {
        return x as f32;
    }
    let a = -dir * gx[y * w + x - 1];
    let b = -dir * gx[y * w + x];
    let c = -dir * gx[y * w + x + 1];
    let denom = a - 2.0 * b + c;
    let delta = if denom.abs() > 1e-3 {
        (0.5 * (a - c) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    x as f32 + delta
}

#[inline]
fn subpixel_peak_y(gy: &[f32], w: usize, h: usize, x: usize, y: usize, dir: f32) -> f32 {
    if y == 0 || y + 1 >= h {
        return y as f32;
    }
    let a = -dir * gy[(y - 1) * w + x];
    let b = -dir * gy[y * w + x];
    let c = -dir * gy[(y + 1) * w + x];
    let denom = a - 2.0 * b + c;
    let delta = if denom.abs() > 1e-3 {
        (0.5 * (a - c) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    y as f32 + delta
}

// ---------------------------------------------------------------------------
// Rifinitura locale ad alta risoluzione
// ---------------------------------------------------------------------------

fn snap_horizontal_edge(
    bg: &Gray,
    gx: &[f32],
    w: usize,
    h: usize,
    p: P,
    dir: f32,
    tol: f32,
) -> Option<P> {
    let yi = p.y.round() as i32;
    if yi < 3 || yi >= h as i32 - 3 {
        return None;
    }
    let y = yi as usize;
    let r = tol.round() as i32;
    let x0 = (p.x.round() as i32 - r).max(4);
    let x1 = (p.x.round() as i32 + r).min(w as i32 - 5);
    let d = 4i32;
    let step = dir.signum() as i32;
    let mut best_s = 0.0f32;
    let mut best_x = None;
    for xi in x0..=x1 {
        let xin = (xi - step * d).clamp(0, w as i32 - 1) as usize;
        let xout = (xi + step * d).clamp(0, w as i32 - 1) as usize;
        let drop = bg.data[y * w + xin] as f32 - bg.data[y * w + xout] as f32;
        let g = -dir * gx[y * w + xi as usize];
        if drop > 10.0 && g > 8.0 {
            let s = g + 0.6 * drop;
            if s > best_s {
                best_s = s;
                best_x = Some(subpixel_peak_x(gx, w, y, xi as usize, dir));
            }
        }
    }
    best_x.map(|nx| P::new(nx, p.y))
}

fn snap_vertical_edge(
    bg: &Gray,
    gy: &[f32],
    w: usize,
    h: usize,
    p: P,
    dir: f32,
    tol: f32,
) -> Option<P> {
    let xi = p.x.round() as i32;
    if xi < 3 || xi >= w as i32 - 3 {
        return None;
    }
    let x = xi as usize;
    let r = tol.round() as i32;
    let y0 = (p.y.round() as i32 - r).max(4);
    let y1 = (p.y.round() as i32 + r).min(h as i32 - 5);
    let d = 4i32;
    let step = dir.signum() as i32;
    let mut best_s = 0.0f32;
    let mut best_y = None;
    for yi in y0..=y1 {
        let yin = (yi - step * d).clamp(0, h as i32 - 1) as usize;
        let yout = (yi + step * d).clamp(0, h as i32 - 1) as usize;
        let drop = bg.data[yin * w + x] as f32 - bg.data[yout * w + x] as f32;
        let g = -dir * gy[yi as usize * w + x];
        if drop > 10.0 && g > 8.0 {
            let s = g + 0.6 * drop;
            if s > best_s {
                best_s = s;
                best_y = Some(subpixel_peak_y(gy, w, h, x, yi as usize, dir));
            }
        }
    }
    best_y.map(|ny| P::new(p.x, ny))
}

fn snap_spine_point(bg: &Gray, w: usize, h: usize, p: P, tol: f32) -> Option<P> {
    let yi = p.y.round() as i32;
    if yi < 4 || yi >= h as i32 - 4 {
        return None;
    }
    let y = yi as usize;
    let r = tol.round() as i32;
    let x0 = (p.x.round() as i32 - r).max(4);
    let x1 = (p.x.round() as i32 + r).min(w as i32 - 5);
    let mut best_v = f32::INFINITY;
    let mut best_x = p.x;
    for xi in x0..=x1 {
        let v = (bg.data[(y - 2) * w + xi as usize] as f32
            + bg.data[y * w + xi as usize] as f32
            + bg.data[(y + 2) * w + xi as usize] as f32)
            / 3.0;
        if v < best_v {
            best_v = v;
            best_x = xi as f32;
        }
    }
    Some(P::new(best_x, p.y))
}

// ---------------------------------------------------------------------------
// 4. Assemblaggio dei due quadrilateri + contorni curvi
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn assemble_spread(
    w: f32,
    h: f32,
    spine: &QuadCurve,
    left_outer: &QuadCurve,
    left_top: &QuadCurve,
    left_bot: &QuadCurve,
    right_outer: &QuadCurve,
    right_top: &QuadCurve,
    right_bot: &QuadCurve,
    edge_support: f32,
    cfg: &DetectConfig,
) -> Option<SpreadDetection> {
    let clamp = |p: P| P::new(p.x.clamp(0.0, w - 1.0), p.y.clamp(0.0, h - 1.0));

    // Intersezioni iterative tra curve (convergono in 3 passi).
    let ix_vh = |v_curve: &QuadCurve, h_curve: &QuadCurve, y_init: f32| -> P {
        let mut y = y_init;
        let mut x = v_curve.eval(y);
        for _ in 0..5 {
            x = v_curve.eval(y);
            y = h_curve.eval(x);
        }
        clamp(P::new(x, y))
    };

    let y_mid = spine.u_mid;
    let tl_l = ix_vh(left_outer, left_top, y_mid - spine.u_half);
    let bl_l = ix_vh(left_outer, left_bot, y_mid + spine.u_half);
    let tr_r = ix_vh(right_outer, right_top, y_mid - spine.u_half);
    let br_r = ix_vh(right_outer, right_bot, y_mid + spine.u_half);

    let st_l = ix_vh(spine, left_top, y_mid - spine.u_half);
    let st_r = ix_vh(spine, right_top, y_mid - spine.u_half);
    let sb_l = ix_vh(spine, left_bot, y_mid + spine.u_half);
    let sb_r = ix_vh(spine, right_bot, y_mid + spine.u_half);

    // Ancoraggio condiviso sulla piega (media se i due lati concordano, evitando
    // scalini innaturali alla rilegatura).
    let spine_top = clamp(P::new(
        spine.eval(0.5 * (st_l.y + st_r.y)),
        0.5 * (st_l.y + st_r.y),
    ));
    let spine_bot = clamp(P::new(
        spine.eval(0.5 * (sb_l.y + sb_r.y)),
        0.5 * (sb_l.y + sb_r.y),
    ));

    let left_quad = Quad::new(tl_l, spine_top, spine_bot, bl_l);
    let right_quad = Quad::new(spine_top, tr_r, br_r, spine_bot);
    let full_quad = Quad::new(tl_l, tr_r, br_r, bl_l);

    if !left_quad.is_convex() || !right_quad.is_convex() || !full_quad.is_convex() {
        return None;
    }
    let area_frac = (left_quad.area() + right_quad.area()) / (w * h);
    if area_frac < cfg.min_area_frac || area_frac > cfg.max_area_frac {
        return None;
    }
    let (fw, fh) = full_quad.size_estimate();
    // Uno spread (due pagine verticali affiancate) è sempre più largo che alto.
    if fw < fh * 1.10 {
        return None;
    }
    let (lw, lh) = left_quad.size_estimate();
    let (rw, rh) = right_quad.size_estimate();
    if lw < 20.0 || rw < 20.0 || lh < 20.0 || rh < 20.0 {
        return None;
    }
    let ratio = (lw / rw).max(rw / lw);
    let h_ratio = (lh / rh).max(rh / lh);
    if ratio > 1.75 || h_ratio > 1.35 {
        return None;
    }

    // Campiona le polilinee curve con raccordo morbido agli estremi della piega.
    let spine_poly: Vec<P> = (0..EDGE_SAMPLES)
        .map(|i| {
            let t = i as f32 / (EDGE_SAMPLES - 1) as f32;
            let y = spine_top.y + (spine_bot.y - spine_top.y) * t;
            clamp(P::new(spine.eval(y), y))
        })
        .collect();

    let sample_h = |curve: &QuadCurve, a: P, b: P| -> Vec<P> {
        let da = a.y - curve.eval(a.x);
        let db = b.y - curve.eval(b.x);
        (0..EDGE_SAMPLES)
            .map(|i| {
                let t = i as f32 / (EDGE_SAMPLES - 1) as f32;
                let x = a.x + (b.x - a.x) * t;
                let y = curve.eval(x) + da * (1.0 - t) + db * t;
                clamp(P::new(x, y))
            })
            .collect()
    };
    let sample_v = |curve: &QuadCurve, a: P, b: P| -> Vec<P> {
        let da = a.x - curve.eval(a.y);
        let db = b.x - curve.eval(b.y);
        (0..EDGE_SAMPLES)
            .map(|i| {
                let t = i as f32 / (EDGE_SAMPLES - 1) as f32;
                let y = a.y + (b.y - a.y) * t;
                let x = curve.eval(y) + da * (1.0 - t) + db * t;
                clamp(P::new(x, y))
            })
            .collect()
    };

    let l_top = sample_h(left_top, tl_l, spine_top);
    let l_bot = sample_h(left_bot, bl_l, spine_bot);
    let l_out = sample_v(left_outer, tl_l, bl_l);

    let r_top = sample_h(right_top, spine_top, tr_r);
    let r_bot = sample_h(right_bot, spine_bot, br_r);
    let r_out = sample_v(right_outer, tr_r, br_r);

    // Contorni chiusi in senso orario.
    let mut l_contour = Vec::with_capacity(EDGE_SAMPLES * 4);
    l_contour.extend_from_slice(&l_top);
    l_contour.extend(spine_poly.iter().skip(1).copied());
    l_contour.extend(l_bot.iter().rev().skip(1).copied());
    l_contour.extend(l_out.iter().rev().skip(1).take(EDGE_SAMPLES - 2).copied());

    let mut r_contour = Vec::with_capacity(EDGE_SAMPLES * 4);
    r_contour.extend_from_slice(&r_top);
    r_contour.extend(r_out.iter().skip(1).copied());
    r_contour.extend(r_bot.iter().rev().skip(1).copied());
    r_contour.extend(spine_poly.iter().rev().skip(1).take(EDGE_SAMPLES - 2).copied());

    let sym_score = (1.0 - (ratio - 1.0) / 1.2).clamp(0.0, 1.0);
    let conf = (0.65 * edge_support.clamp(0.0, 1.0) + 0.20 * sym_score + 0.15 * area_frac.min(0.8) / 0.8)
        .clamp(0.0, 1.0);

    Some(SpreadDetection {
        quad: full_quad,
        left: PageSpread {
            quad: left_quad,
            top: l_top,
            bottom: l_bot,
            outer: l_out,
            contour: l_contour,
        },
        right: PageSpread {
            quad: right_quad,
            top: r_top,
            bottom: r_bot,
            outer: r_out,
            contour: r_contour,
        },
        spine: spine_poly,
        confidence: conf,
    })
}

// ---------------------------------------------------------------------------
// Fit quadratico robusto (RANSAC lineare + IRLS Huber quadratico)
// ---------------------------------------------------------------------------

/// Fitta `v(u) = c0 + c1*t + c2*t^2` in modo robusto agli outlier (es. dita
/// sul margine o artefatti locali), limitando la curvatura `|c2| <= max_c2`.
fn fit_robust_quad(pts: &[(f32, f32)], max_c2: f32) -> Option<QuadCurve> {
    if pts.len() < 3 {
        return None;
    }
    let u_min = pts.iter().map(|p| p.0).fold(f32::INFINITY, f32::min);
    let u_max = pts.iter().map(|p| p.0).fold(f32::NEG_INFINITY, f32::max);
    let u_mid = 0.5 * (u_min + u_max);
    let u_half = (0.5 * (u_max - u_min)).max(1.0);

    let ts: Vec<(f32, f32)> = pts.iter().map(|&(u, v)| ((u - u_mid) / u_half, v)).collect();

    // 1. Inizializzazione RANSAC con retta (2 punti): scarta subito le dita o
    //    i picchi spuri sul margine.
    let n = ts.len();
    let mut best_inliers = 0usize;
    let mut best_line = (0.0f32, 0.0f32);
    let inlier_tol = (max_c2 * 0.6).clamp(3.0, 12.0);
    for i in 0..n {
        for j in (i + 1)..n {
            let dt = ts[j].0 - ts[i].0;
            if dt.abs() < 0.2 {
                continue;
            }
            let c1 = (ts[j].1 - ts[i].1) / dt;
            let c0 = ts[i].1 - c1 * ts[i].0;
            let inliers = ts
                .iter()
                .filter(|&&(t, v)| (v - (c0 + c1 * t)).abs() <= inlier_tol)
                .count();
            if inliers > best_inliers {
                best_inliers = inliers;
                best_line = (c0, c1);
            }
        }
    }

    // 2. IRLS Huber sul modello quadratico `c0 + c1*t + c2*t^2`.
    let mut c = [best_line.0 as f64, best_line.1 as f64, 0.0f64];
    let delta = 3.0f64;
    for iter in 0..5 {
        let mut ata = [[0.0f64; 3]; 3];
        let mut atb = [0.0f64; 3];
        // Leggera regolarizzazione su c2 per evitare oscillazioni con pochi punti.
        ata[2][2] += 0.05;
        for &(t, v) in &ts {
            let td = t as f64;
            let pred = c[0] + c[1] * td + c[2] * td * td;
            let r = (v as f64 - pred).abs();
            // Al primo passo scarta forte gli outlier lontani dalla retta RANSAC.
            let w = if iter == 0 && r > inlier_tol as f64 * 1.5 {
                0.02
            } else if r <= delta {
                1.0
            } else {
                delta / r
            };
            let phi = [1.0, td, td * td];
            for r_i in 0..3 {
                atb[r_i] += w * phi[r_i] * v as f64;
                for c_j in 0..3 {
                    ata[r_i][c_j] += w * phi[r_i] * phi[c_j];
                }
            }
        }
        if let Some(sol) = solve3x3(ata, atb) {
            c = sol;
            c[2] = c[2].clamp(-(max_c2 as f64), max_c2 as f64);
        } else {
            break;
        }
    }

    Some(QuadCurve {
        u_mid,
        u_half,
        c0: c[0] as f32,
        c1: c[1] as f32,
        c2: c[2] as f32,
    })
}

fn solve3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut piv = col;
        for r in (col + 1)..3 {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if a[piv][col].abs() < 1e-10 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        let div = a[col][col];
        for r in (col + 1)..3 {
            let f = a[r][col] / div;
            for k in col..3 {
                a[r][k] -= f * a[col][k];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0f64; 3];
    for r in (0..3).rev() {
        let mut s = b[r];
        for k in (r + 1)..3 {
            s -= a[r][k] * x[k];
        }
        x[r] = s / a[r][r];
    }
    if x.iter().all(|v| v.is_finite()) {
        Some(x)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Utility geometriche
// ---------------------------------------------------------------------------

trait LerpF32 {
    fn lerp_f32(self, other: f32, t: f32) -> f32;
}

impl LerpF32 for f32 {
    #[inline]
    fn lerp_f32(self, other: f32, t: f32) -> f32 {
        self + (other - self) * t
    }
}

fn slice_percentile(s: &[f32], q: f32) -> f32 {
    if s.is_empty() {
        return 0.0;
    }
    let mut tmp = s.to_vec();
    let k = ((tmp.len() - 1) as f32 * q).round() as usize;
    *tmp.select_nth_unstable_by(k, |a, b| a.partial_cmp(b).unwrap()).1
}

pub fn sample_polyline(pts: &[P], t: f32) -> P {
    if pts.is_empty() {
        return P::default();
    }
    if pts.len() == 1 {
        return pts[0];
    }
    let u = t.clamp(0.0, 1.0) * (pts.len() - 1) as f32;
    let i = (u.floor() as usize).min(pts.len() - 2);
    pts[i].lerp(pts[i + 1], u - i as f32)
}

fn polyline_len(pts: &[P]) -> f32 {
    pts.windows(2).map(|w| w[0].dist(w[1])).sum()
}

/// Bilineare helper usato solo nei test (evita warning se non usato altrove).
#[allow(dead_code)]
fn _keep_bilinear(g: &Gray) -> u8 {
    bilinear_gray(g, 0.0, 0.0, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Costruisce una scena sintetica di libro aperto con:
    /// - bordo superiore e inferiore curvi (avvallamento alla piega);
    /// - gradiente di illuminazione sinistra->destra (come una lampada asimmetrica);
    /// - blocco pagine beige a sinistra (opzionale);
    /// - dito sul margine sinistro (opzionale).
    fn synthetic_book(
        uneven_light: bool,
        left_page_stack: bool,
        left_finger: bool,
    ) -> (Gray, f32, f32, f32, f32, f32) {
        let (w, h) = (960usize, 720usize);
        let mut img = Gray::new(w, h, 85); // scrivania in legno scuro

        let x_left = 150.0f32;
        let x_spine = 475.0f32;
        let x_right = 820.0f32;
        let y_top_outer = 110.0f32;
        let y_bot_outer = 610.0f32;

        // Funzioni di curvatura del bordo superiore e inferiore (scendono di 26 px alla piega).
        let y_top_at = |x: f32| -> f32 {
            let d = if x < x_spine {
                (x_spine - x) / (x_spine - x_left)
            } else {
                (x - x_spine) / (x_right - x_spine)
            };
            // Avvallamento vicino alla piega.
            y_top_outer + 26.0 * (1.0 - d).powi(2)
        };
        let y_bot_at = |x: f32| -> f32 {
            let d = if x < x_spine {
                (x_spine - x) / (x_spine - x_left)
            } else {
                (x - x_spine) / (x_right - x_spine)
            };
            y_bot_outer + 18.0 * (1.0 - d).powi(2)
        };

        for y in 0..h {
            let yf = y as f32;
            for x in 0..w {
                let xf = x as f32;
                // Blocco pagine beige a sinistra (35 px di spessore, più scuro della pagina bianca).
                if left_page_stack
                    && xf >= x_left - 36.0
                    && xf < x_left
                    && yf >= y_top_outer + 5.0
                    && yf <= y_bot_outer - 5.0
                {
                    img.set(x, y, 168);
                    continue;
                }
                if xf >= x_left && xf <= x_right && yf >= y_top_at(xf) && yf <= y_bot_at(xf) {
                    let mut v = if uneven_light {
                        // Pagina sinistra più in ombra (~205), destra molto luminosa (~248).
                        205.0 + 43.0 * ((xf - x_left) / (x_right - x_left))
                    } else {
                        238.0
                    };
                    // Ombra della piega centrale.
                    let ds = (xf - x_spine) / 14.0;
                    v -= 55.0 * (-ds * ds).exp();
                    // Righe di testo.
                    let in_text_x = (xf > x_left + 35.0 && xf < x_spine - 35.0)
                        || (xf > x_spine + 35.0 && xf < x_right - 35.0);
                    let in_text_y = yf > y_top_at(xf) + 45.0 && yf < y_bot_at(xf) - 45.0;
                    if in_text_x && in_text_y && ((y % 22) < 5) && ((x % 14) < 9) {
                        v = 35.0;
                    }
                    img.set(x, y, v.clamp(0.0, 255.0) as u8);
                }
            }
        }

        // Dito che copre il margine esterno sinistro a metà altezza.
        if left_finger {
            for y in 310..390 {
                for x in 120..205 {
                    img.set(x, y, 150);
                }
            }
        }

        (img, x_left, x_spine, x_right, y_top_outer, y_bot_outer)
    }

    #[test]
    fn detects_curved_book_with_uneven_lighting_and_stack() {
        let (img, xl, xs, xr, yt, yb) = synthetic_book(true, true, false);
        let det = detect_spread_detailed(&img, &DetectConfig::default())
            .expect("spread non rilevato");
        assert!((det.left.quad.tl.x - xl).abs() < 10.0, "left.tl.x={} attesa={xl}", det.left.quad.tl.x);
        assert!((det.left.quad.tl.y - yt).abs() < 10.0, "left.tl.y={} attesa={yt}", det.left.quad.tl.y);
        assert!((det.right.quad.tr.x - xr).abs() < 10.0, "right.tr.x={} attesa={xr}", det.right.quad.tr.x);
        assert!((det.right.quad.br.y - yb).abs() < 10.0, "right.br.y={} attesa={yb}", det.right.quad.br.y);
        // La piega deve seguire l'avvallamento (+26 px) in alto!
        let spine_top = det.left.quad.tr;
        assert!((spine_top.x - xs).abs() < 10.0, "spine_top.x={} attesa={xs}", spine_top.x);
        assert!(
            spine_top.y > det.left.quad.tl.y + 10.0,
            "spine_top.y={} dovrebbe scendere rispetto a tl.y={}",
            spine_top.y,
            det.left.quad.tl.y
        );
    }

    #[test]
    fn bridges_over_finger_on_outer_margin() {
        let (img, xl, _xs, xr, _yt, _yb) = synthetic_book(false, false, true);
        let det = detect_spread_detailed(&img, &DetectConfig::default())
            .expect("spread con dito non rilevato");
        assert!((det.left.quad.tl.x - xl).abs() < 10.0, "left.tl.x={} attesa={xl}", det.left.quad.tl.x);
        assert!((det.left.quad.bl.x - xl).abs() < 10.0, "left.bl.x={} attesa={xl}", det.left.quad.bl.x);
        assert!((det.right.quad.tr.x - xr).abs() < 10.0, "right.tr.x={} attesa={xr}", det.right.quad.tr.x);
    }

    #[test]
    fn single_vertical_page_is_not_detected_as_spread() {
        let (w, h) = (960usize, 720usize);
        let mut img = Gray::new(w, h, 85);
        // Copertina/pagina singola verticale (larghezza < altezza) con titolo centrato.
        for y in 80..640 {
            for x in 280..680 {
                let mut v = 235u8;
                if y > 200 && y < 480 && (y % 28) < 6 && x > 330 && x < 630 {
                    v = 40;
                }
                img.set(x, y, v);
            }
        }
        assert!(
            detect_spread_detailed(&img, &DetectConfig::default()).is_none(),
            "una pagina singola verticale non deve essere scambiata per uno spread"
        );
    }
}
