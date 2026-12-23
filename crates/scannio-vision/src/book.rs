//! Libri aperti: piega centrale e dita sui margini.
//!
//! Uno spread (due pagine affiancate) rettificato ha, fra le pagine, una
//! valle di luminanza (l'ombra della piega) oppure almeno una fascia senza
//! inchiostro (i margini interni). La piega si cerca solo vicino al centro,
//! così le colonne di testo non vengono scambiate per una piega.
//!
//! Le dita che tengono il libro aperto stanno sui margini esterni: si cercano
//! pixel color pelle che toccano il bordo esterno della pagina e si sbiancano
//! nel render finale.

use scannio_core::image::{Gray, Rgb};

use crate::{binarize, illum};

/// Lato della pagina dentro lo spread: decide dove stanno le dita.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

/// Posizione della piega nell'immagine di analisi.
#[derive(Clone, Copy, Debug)]
pub struct Gutter {
    pub x: f32,
    /// 0..1: profondità relativa della valle (o 0,3 se trovata come fascia
    /// bianca senza ombra).
    pub confidence: f32,
}

/// Cerca la piega di uno spread. `None` se l'immagine non sembra due pagine
/// affiancate (proporzioni da pagina singola o nessun indizio al centro).
pub fn find_gutter(view: &Gray) -> Option<Gutter> {
    let (w, h) = (view.w, view.h);
    // Due pagine verticali affiancate sono più larghe che alte.
    if w < 100 || (w as f32) < h as f32 * 1.1 {
        return None;
    }
    let (y0, y1) = (h / 10, h - h / 10);
    // Profilo per colonne dello **sfondo**: un massimo locale su una copia
    // ridotta cancella i caratteri (stretti) ma non l'ombra della piega
    // (larga). Sul grigio grezzo una colonna di testo fitta sembra una valle.
    let (small, s) = scannio_core::image::downscale_to(view, 360);
    let paper_only = scannio_core::image::dilate(&small, 3);
    let (sw, sh) = (paper_only.w, paper_only.h);
    let (sy0, sy1) = (sh / 10, sh - sh / 10);
    let mut col = vec![0f32; w];
    for (x, c) in col.iter_mut().enumerate() {
        let sx = ((x as f32 * s) as usize).min(sw - 1);
        let mut acc = 0u32;
        for y in sy0..sy1 {
            acc += paper_only.data[y * sw + sx] as u32;
        }
        *c = acc as f32 / (sy1 - sy0) as f32;
    }
    let col = smooth(&col, (w / 120).max(2));
    let (lo, hi) = ((w as f32 * 0.35) as usize, (w as f32 * 0.65) as usize);
    let (xm, vm) = (lo..hi)
        .map(|x| (x, col[x]))
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())?;
    let mut paper: Vec<f32> = col[w * 15 / 100..w * 35 / 100]
        .iter()
        .chain(&col[w * 65 / 100..w * 85 / 100])
        .copied()
        .collect();
    paper.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p = paper[paper.len() * 3 / 4].max(1.0);
    let depth = (p - vm) / p;
    log::debug!("piega: x={xm} profondità={depth:.3}");
    if depth > 0.06 {
        return Some(Gutter {
            x: xm as f32,
            confidence: (depth / 0.2).min(1.0),
        });
    }

    // Nessuna ombra (libro ben appiattito, luce frontale): la fascia senza
    // inchiostro più larga vicino al centro.
    let bin = binarize::binarize_auto(&illum::flatten(view, 1.0), 0.03);
    let limit = ((y1 - y0) as f32 * 0.005) as u32;
    let (mut best, mut run_start, mut best_run) = (None, None, 0usize);
    for x in lo..=hi {
        let ink = if x < hi {
            (y0..y1).filter(|&y| bin.data[y * w + x] == 0).count() as u32
        } else {
            u32::MAX
        };
        match (ink <= limit, run_start) {
            (true, None) => run_start = Some(x),
            (false, Some(s)) => {
                if x - s > best_run {
                    best_run = x - s;
                    best = Some((s + x) as f32 / 2.0);
                }
                run_start = None;
            }
            _ => {}
        }
    }
    if best_run as f32 >= w as f32 * 0.01 {
        best.map(|x| Gutter { x, confidence: 0.3 })
    } else {
        None
    }
}

fn smooth(v: &[f32], r: usize) -> Vec<f32> {
    let n = v.len();
    (0..n)
        .map(|i| {
            let (a, b) = (i.saturating_sub(r), (i + r + 1).min(n));
            v[a..b].iter().sum::<f32>() / (b - a) as f32
        })
        .collect()
}

/// Pelle in YCbCr (intervalli classici di Chai & Ngan, robusti alla luce).
#[inline]
pub fn is_skin(c: [f32; 3]) -> bool {
    let cb = 128.0 - 0.168_736 * c[0] - 0.331_264 * c[1] + 0.5 * c[2];
    let cr = 128.0 + 0.5 * c[0] - 0.418_688 * c[1] - 0.081_312 * c[2];
    (77.0..=127.0).contains(&cb) && (133.0..=173.0).contains(&cr) && c[0] > 60.0
}

/// Maschera delle dita (255 = dito) su una griglia `w x h` della pagina.
/// `sample(x, y)` restituisce il colore sorgente nel punto della griglia.
/// Tiene solo le macchie color pelle che toccano il bordo esterno (o quello
/// inferiore) e stanno nella fascia dei margini: titoli rossi o illustrazioni
/// al centro della pagina non vengono toccati.
pub fn finger_mask<F>(w: usize, h: usize, side: Side, sample: F) -> Option<Gray>
where
    F: Fn(usize, usize) -> Option<[f32; 3]>,
{
    let band_x = w * 14 / 100;
    let band_y = h * 14 / 100;
    let in_band = |x: usize, y: usize| {
        let outer = match side {
            Side::Left => x < band_x,
            Side::Right => x >= w - band_x,
        };
        outer || y >= h - band_y
    };
    // Stima il colore mediano della carta al centro pagina: la carta antica o
    // ingiallita cade spesso nell'intervallo YCbCr della pelle, quindi si
    // mascherano solo pixel che si staccano nettamente dal fondo carta.
    let mut rs = Vec::new();
    let mut gs = Vec::new();
    let mut bs = Vec::new();
    let step_x = (w / 24).max(1);
    let step_y = (h / 24).max(1);
    for y in (h / 5..h * 4 / 5).step_by(step_y) {
        for x in (w / 4..w * 3 / 4).step_by(step_x) {
            if let Some(c) = sample(x, y) {
                // Esclude l'inchiostro scuro dalla stima del fondo carta.
                if c[0] + c[1] + c[2] > 300.0 {
                    rs.push(c[0]);
                    gs.push(c[1]);
                    bs.push(c[2]);
                }
            }
        }
    }
    let paper = if rs.len() >= 8 {
        let med = |v: &mut Vec<f32>| {
            let k = v.len() / 2;
            *v.select_nth_unstable_by(k, |a, b| a.partial_cmp(b).unwrap()).1
        };
        Some([med(&mut rs), med(&mut gs), med(&mut bs)])
    } else {
        None
    };
    let is_finger = |c: [f32; 3]| -> bool {
        if !is_skin(c) {
            return false;
        }
        match paper {
            Some(p) => {
                let d2 = (c[0] - p[0]).powi(2) + (c[1] - p[1]).powi(2) + (c[2] - p[2]).powi(2);
                d2 > 38.0 * 38.0
            }
            None => true,
        }
    };

    // Convenzione di label_components: 0 = oggetto.
    let mut skin = Gray::new(w, h, 255);
    let mut any = false;
    for y in 0..h {
        for x in 0..w {
            if in_band(x, y) && sample(x, y).map(is_finger).unwrap_or(false) {
                skin.data[y * w + x] = 0;
                any = true;
            }
        }
    }
    if !any {
        return None;
    }
    let (labels, comps) = binarize::label_components(&skin);
    let touches: Vec<bool> = comps
        .iter()
        .map(|c| {
            let edge = match side {
                Side::Left => c[0] <= 2,
                Side::Right => c[2] + 3 >= w,
            };
            (edge || c[3] + 3 >= h) && c[4] >= (w * h) / 4000
        })
        .collect();
    let mut mask = Gray::new(w, h, 0);
    let mut kept = 0usize;
    for (i, &l) in labels.iter().enumerate() {
        if l != 0 && touches[l as usize - 1] {
            mask.data[i] = 255;
            kept += 1;
        }
    }
    if kept == 0 {
        return None;
    }
    // Margine di sicurezza: l'ombra del dito resta fuori dalla soglia colore.
    Some(scannio_core::image::dilate(&mask, 3))
}

/// Ricompone una maschera su RGB (solo per i test e il debug).
pub fn paint_mask(img: &mut Rgb, mask: &Gray) {
    for y in 0..img.h {
        for x in 0..img.w {
            let mx = x * mask.w / img.w;
            let my = y * mask.h / img.h;
            if mask.data[my * mask.w + mx] != 0 {
                img.set(x, y, [255, 255, 255]);
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Spread sintetico: due pagine di testo, piega in ombra a `gx`.
    pub fn spread(w: usize, h: usize, gx: usize, shadow: bool) -> Gray {
        let mut g = Gray::new(w, h, 236);
        if shadow {
            for x in 0..w {
                let d = (x as f32 - gx as f32) / (w as f32 * 0.02);
                let v = 236.0 - 80.0 * (-d * d).exp();
                for y in 0..h {
                    g.set(x, y, v as u8);
                }
            }
        }
        for (x0, x1) in [(w / 20, gx - w / 20), (gx + w / 20, w - w / 20)] {
            for line in 0..(h / 30) {
                let y = h / 12 + line * 24;
                if y + 9 >= h - h / 12 {
                    break;
                }
                for yy in y..y + 9 {
                    for x in x0..x1 - (line * 13) % (w / 10) {
                        g.set(x, yy, 30);
                    }
                }
            }
        }
        g
    }

    #[test]
    fn finds_shadowed_gutter() {
        let g = spread(1400, 1000, 690, true);
        let gt = find_gutter(&g).expect("piega non trovata");
        assert!((gt.x - 690.0).abs() < 14.0, "piega a {}", gt.x);
    }

    #[test]
    fn finds_blank_gutter_without_shadow() {
        let g = spread(1400, 1000, 720, false);
        let gt = find_gutter(&g).expect("piega non trovata");
        assert!((gt.x - 720.0).abs() < 14.0, "piega a {}", gt.x);
    }

    #[test]
    fn single_page_is_not_split() {
        assert!(find_gutter(&Gray::new(700, 1000, 236)).is_none());
    }

    #[test]
    fn finger_on_outer_margin_only() {
        let (w, h) = (300usize, 400usize);
        let skin = [224.0, 172.0, 140.0];
        let paper = [236.0, 236.0, 236.0];
        // Dito sul bordo sinistro; "titolo" color pelle al centro.
        let sample = |x: usize, y: usize| {
            let finger = x < 30 && (180..230).contains(&y);
            let title = (120..180).contains(&x) && (40..60).contains(&y);
            Some(if finger || title { skin } else { paper })
        };
        let m = finger_mask(w, h, Side::Left, sample).expect("dito non trovato");
        assert_eq!(m.get(10, 200), 255);
        assert_eq!(m.get(150, 50), 0, "il titolo centrale non va toccato");
        assert!(finger_mask(w, h, Side::Right, sample).is_none());
    }
}
