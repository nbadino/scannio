//! Rilevamento automatico del foglio.
//!
//! Strategia multi-ipotesi pensata per superare i limiti dei metodi classici
//! (contorno singolo oppure Hough puro):
//!
//! 1. **Hough**: le rette dominanti danno i quattro lati anche con margini
//!    rumorosi, testi e ombre; la combinazione è guidata dalla geometria.
//! 2. **Regione delimitata dai bordi**: si chiudono i bordi e si cerca la
//!    componente connessa più grande che non tocca il bordo immagine. Funziona
//!    quando il foglio è completamente dentro l'inquadratura e il contorno non
//!    è una linea netta.
//! 3. **Raffinamento locale**: ogni lato viene rifittato sui gradienti a piena
//!    risoluzione con RANSAC, accettando solo punti il cui gradiente è
//!    perpendicolare al lato (i caratteri non spostano più il bordo).
//!
//! Ogni ipotesi viene valutata con un punteggio composito (copertura dei bordi,
//! plausibilità geometrica, contrasto interno/esterno, uniformità interna) e
//! vince la migliore.

use scannio_core::geom::{convex_hull, min_area_rect, simplify_polyline, P, Quad};
use rayon::prelude::*;
use scannio_core::image::{bilinear_gray, dilate, downscale_to, gaussian_blur, median3, sobel, Gray};

use crate::lines::{fit_line_ransac, hough_peaks, line_coverage, Line};
use crate::{binarize, illum};

/// Configurazione del rilevatore.
#[derive(Clone, Debug)]
pub struct DetectConfig {
    /// Lato massimo dell'immagine di lavoro per la ricerca grossolana.
    pub max_side: usize,
    /// Area minima del foglio rispetto all'immagine.
    pub min_area_frac: f32,
    /// Area massima del foglio rispetto all'immagine.
    pub max_area_frac: f32,
    /// Numero massimo di ipotesi valutate.
    pub max_candidates: usize,
}

impl Default for DetectConfig {
    fn default() -> Self {
        Self {
            max_side: 640,
            min_area_frac: 0.04,
            max_area_frac: 0.985,
            max_candidates: 1200,
        }
    }
}

/// Come è stato trovato il foglio.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Hough,
    Region,
    TextRegion,
    Paper,
    Background,
    None,
}

impl Method {
    pub fn as_str(&self) -> &'static str {
        match self {
            Method::Hough => "hough",
            Method::Region => "region",
            Method::TextRegion => "text_region",
            Method::Paper => "paper",
            Method::Background => "background",
            Method::None => "none",
        }
    }
}

/// Risultato del rilevamento.
#[derive(Clone, Debug)]
pub struct Detection {
    pub quad: Quad,
    /// Punteggio composito 0..1.
    pub confidence: f32,
    pub method: Method,
}

impl Detection {
    pub fn area_frac(&self, w: usize, h: usize) -> f32 {
        self.quad.area() / (w * h) as f32
    }
}

struct EdgeMaps {
    edges: Vec<bool>,
    thick: Vec<bool>,
}

fn edge_maps(work: &Gray) -> EdgeMaps {
    let (w, h) = (work.w, work.h);
    let (gx, gy) = sobel(work);
    let mut mag = vec![0f32; w * h];
    for i in 0..w * h {
        mag[i] = (gx[i] * gx[i] + gy[i] * gy[i]).sqrt();
    }
    // Soglia alta legata alla distribuzione reale: con molto testo il 90°
    // percentile è troppo basso e produce bordi spuri.
    // Soglia bassa: su scrivania chiara il bordo carta vale pochi livelli;
    // le rette spurie le scarta il punteggio a contrasto orientato.
    let high = percentile_f32(&mag, 90.0).max(22.0);
    let low = high * 0.45;
    // Soppressione dei non-massimi lungo il gradiente (Canny): bordi di 1 px,
    // così la lunghezza di una catena misura davvero una linea.
    let mut thin = vec![0f32; w * h];
    for y in 1..h.saturating_sub(1) {
        for x in 1..w - 1 {
            let i = y * w + x;
            let m = mag[i];
            if m < low {
                continue;
            }
            let (ax, ay) = (gx[i].abs(), gy[i].abs());
            let (a, b) = if ax > 2.414 * ay {
                (mag[i - 1], mag[i + 1])
            } else if ay > 2.414 * ax {
                (mag[i - w], mag[i + w])
            } else if (gx[i] > 0.0) == (gy[i] > 0.0) {
                (mag[i - w - 1], mag[i + w + 1])
            } else {
                (mag[i - w + 1], mag[i + w - 1])
            };
            if m >= a && m >= b {
                thin[i] = m;
            }
        }
    }
    let edges = long_thin_edges(&hysteresis_mask(&thin, w, h, low, high), w, h);
    EdgeMaps {
        thick: dilate_bool(&edges, w, h, 5),
        edges,
    }
}

/// Rileva il foglio nell'immagine. `None` se non c'è nulla di credibile.
pub fn detect_page(gray: &Gray, cfg: &DetectConfig) -> Option<Detection> {
    let t0 = std::time::Instant::now();
    let (small, scale) = downscale_to(gray, cfg.max_side);
    let work = gaussian_blur(&median3(&small), 1.1);
    let (w, h) = (work.w, work.h);
    let maps = edge_maps(&work);

    log::debug!("det: prep+bordi {} ms", t0.elapsed().as_millis());
    let ink = ink_bbox(&work);
    log::debug!("inchiostro: {:?} ({} ms)", ink, t0.elapsed().as_millis());

    // Tutte le ipotesi passano dallo stesso punteggio: nessuna scorciatoia
    // con priorità fissa, così vince chi ha davvero un bordo carta/sfondo.
    // La carta è la regione chiara: si provano più soglie fra Otsu e il
    // bianco, perché una scrivania chiara si fonde col foglio a soglia bassa.
    // Le tre famiglie di ipotesi sono indipendenti e girano in parallelo.
    let white = scannio_core::image::percentile(&work, 97.0) as f32;
    let otsu = scannio_core::image::otsu_threshold(&work) as f32;
    let (hough, (region, bright)) = rayon::join(
        || hough_candidates(&maps, w, h, cfg),
        || {
            rayon::join(
                || region_candidate(&maps.thick, w, h, 6.0),
                || {
                    if white < 140.0 {
                        return Vec::new();
                    }
                    let lo = otsu.min(white - 40.0).max(40.0);
                    let hi = white - 10.0;
                    (0..6)
                        .into_par_iter()
                        .filter_map(|i| bright_candidate_at(&work, lo + (hi - lo) * i as f32 / 5.0))
                        .collect::<Vec<_>>()
                },
            )
        },
    );
    let mut cands: Vec<(Quad, Method)> = hough.into_iter().map(|q| (q, Method::Hough)).collect();
    cands.extend(region.map(|q| (q, Method::Region)));
    cands.extend(ink.and_then(|b| text_region_candidate(&work, b)).map(|q| (q, Method::TextRegion)));
    cands.extend(bright.into_iter().map(|q| (q, Method::Paper)));
    if let Some(q) = crate::spread::detect_single_page_quad(&work, cfg) {
        cands.push((q, Method::Paper));
    }

    // Bianco carta e livello tipico della scena, indipendenti dal candidato:
    // servono a capire se un lato sul bordo del fotogramma taglia carta.
    let scene = (white, scannio_core::image::percentile(&work, 50.0) as f32);
    log::debug!("det: {} candidati in {} ms", cands.len(), t0.elapsed().as_millis());
    let scored: Vec<(f32, Quad, Method)> = cands
        .par_iter()
        .filter_map(|&(q, method)| {
            if !q.is_convex() {
                return None;
            }
            let area_frac = q.area() / (w * h) as f32;
            if area_frac < cfg.min_area_frac || area_frac > cfg.max_area_frac {
                return None;
            }
            // Il documento contiene il proprio testo: un quadrilatero che
            // taglia il blocco di inchiostro pesa poco.
            let mut containment = 1.0f32;
            // Griglia 5x5 sul riquadro dell'inchiostro, non i soli angoli: su
            // un foglio ruotato gli angoli del riquadro (allineato agli assi)
            // escono dalla carta e penalizzavano proprio il quadrilatero giusto.
            if let Some((bx0, by0, bx1, by1)) = ink {
                let poly = grow_quad(&q, 0.05).poly();
                let inside = (0..25)
                    .filter(|k| {
                        let (u, v) = ((k % 5) as f32 / 4.0, (k / 5) as f32 / 4.0);
                        point_in_poly(&poly, P::new(bx0 + (bx1 - bx0) * u, by0 + (by1 - by0) * v))
                    })
                    .count();
                containment = (inside as f32 / 25.0).powi(2).max(0.2);
            }
            Some((score_quad(&q, &work, cfg, scene) * containment, q, method))
        })
        .collect();
    if let Some(dir) = std::env::var_os("SCANNIO_DEBUG_DIR") {
        let dir = std::path::Path::new(&dir);
        let mut data = format!("P5 {} {} 255
", work.w, work.h).into_bytes();
        data.extend_from_slice(&work.data);
        let _ = std::fs::write(dir.join("0_work.pgm"), data);
        let mut data = format!("P5 {} {} 255
", work.w, work.h).into_bytes();
        data.extend(maps.edges.iter().map(|&e| if e { 255u8 } else { 0 }));
        let _ = std::fs::write(dir.join("0_edges.pgm"), data);
        let txt: String = scored
            .iter()
            .map(|(s, q, m)| {
                let c = q.corners();
                format!("{s:.3} {m:?} {} {} {} {} {} {} {} {}
", c[0].x, c[0].y, c[1].x, c[1].y, c[2].x, c[2].y, c[3].x, c[3].y)
            })
            .collect();
        let _ = std::fs::write(dir.join("0_cands.txt"), txt);
    }
    for (score, q, method) in &scored {
        log::debug!("candidato {method:?}: score={score:.3} area={:.3}", q.area() / (w * h) as f32);
    }
    // I migliori candidati vengono rifiniti spostando ogni lato in parallelo:
    // corregge i lati che tagliano la carta (riflessi, bordo a basso
    // contrasto) o che sbordano sulla scrivania.
    let mut top = scored.clone();
    top.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    top.truncate(5);
    let best = top
        .par_iter()
        .map(|&(s, q, method)| {
            let factor = if s > 0.0 { s / score_quad(&q, &work, cfg, scene) } else { 1.0 };
            let oq = optimize_sides(&q, &work, cfg, scene);
            let os = score_quad(&oq, &work, cfg, scene) * factor;
            if os > s {
                (os, oq, method)
            } else {
                (s, q, method)
            }
        })
        .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap())
        .map(|(s, q, method)| Detection { quad: q, confidence: s, method });

    log::debug!("det: punteggi+ottimizzazione {} ms", t0.elapsed().as_millis());
    let det = best?;
    if det.confidence < 0.25 {
        return None;
    }

    // Riporta il quadrilatero a piena risoluzione e rifinisci sui gradienti.
    let to_full = |p: P| P::new(p.x / scale, p.y / scale);
    let full_quad = Quad::new(
        to_full(det.quad.tl),
        to_full(det.quad.tr),
        to_full(det.quad.br),
        to_full(det.quad.bl),
    );
    let refined = refine_quad(gray, &full_quad, cfg.max_side);
    let diag = gray.w.max(gray.h) as f32;
    let quad = if refined.is_convex() && corners_close(&refined, &full_quad, 0.06, diag) {
        refined
    } else {
        full_quad
    };

    Some(Detection {
        quad,
        confidence: det.confidence,
        method: det.method,
    })
}

fn corners_close(a: &Quad, b: &Quad, frac: f32, diag: f32) -> bool {
    let tol = diag * frac;
    a.corners()
        .iter()
        .zip(b.corners().iter())
        .all(|(p, q)| p.dist(*q) <= tol)
}

// ---------------------------------------------------------------------------
// Ipotesi Hough
// ---------------------------------------------------------------------------

fn hough_candidates(maps: &EdgeMaps, w: usize, h: usize, cfg: &DetectConfig) -> Vec<Quad> {
    let diag = ((w * w + h * h) as f32).sqrt();
    let min_votes = ((w.min(h)) as f32 * 0.18) as u32;
    let peaks = hough_peaks(&maps.edges, w, h, 0.5, min_votes.max(16), 140);

    // Copertura reale (maschera non dilatata) e lunghezza del tratto coperto.
    let mut lines: Vec<(Line, f32, f32)> = Vec::new(); // (retta, copertura, voti)
    for pk in &peaks {
        // Densità sul tratto coperto, non sull'intera retta: un lato visibile
        // solo in parte (contrasto nullo altrove) resta un candidato valido.
        let (cov, span, covered) = line_coverage(&pk.line, &maps.edges, w, h, 1.6);
        let dense = covered as f32 / span.max(1.0);
        if dense >= 0.6 && span >= diag * 0.15 {
            lines.push((pk.line, cov.max(dense * 0.5), pk.votes as f32));
        }
    }
    if lines.len() < 4 {
        return Vec::new();
    }

    // Deduplica: rette con angolo entro 4° e ρ entro 10 px sono la stessa.
    lines.sort_by(|a, b| (b.1 * b.2).partial_cmp(&(a.1 * a.2)).unwrap());
    let mut unique: Vec<(Line, f32, f32)> = Vec::new();
    for cand in lines {
        let dup = unique.iter().any(|(l, _, _)| {
            ang_diff_deg(l.orientation_deg(), cand.0.orientation_deg()) < 4.0
                && (l.rho - cand.0.rho).abs() < 10.0
        });
        if !dup {
            unique.push(cand);
        }
    }
    unique.truncate(32);
    if unique.len() < 4 {
        return Vec::new();
    }

    // Asse dominante mod 90°: un foglio ha lati a α e α+90.
    let (mut sx, mut sy) = (0f32, 0f32);
    for (l, cov, votes) in &unique {
        let a = l.orientation_deg().to_radians() * 4.0;
        let weight = (*cov * *votes).max(1.0);
        sx += a.cos() * weight;
        sy += a.sin() * weight;
    }
    let axis = (sy.atan2(sx) / 4.0).to_degrees().rem_euclid(90.0);

    let mut class_a: Vec<Line> = Vec::new();
    let mut class_b: Vec<Line> = Vec::new();
    for (l, _, _) in &unique {
        let o = l.orientation_deg();
        if ang_diff_deg(o, axis) < 30.0 {
            class_a.push(*l);
        } else if ang_diff_deg(o, axis + 90.0) < 30.0 {
            class_b.push(*l);
        }
    }
    class_a.truncate(10);
    class_b.truncate(10);
    // I bordi dell'inquadratura sono lati possibili: un foglio che esce dal
    // fotogramma va ritagliato lì, non su una piega o un angolo arricciato.
    let borders = [
        Line::new(0.0, 1.0),
        Line::new(0.0, w as f32 - 2.0),
        Line::new(std::f32::consts::FRAC_PI_2, 1.0),
        Line::new(std::f32::consts::FRAC_PI_2, h as f32 - 2.0),
    ];
    for l in borders {
        let o = l.orientation_deg();
        if ang_diff_deg(o, axis) < 30.0 {
            class_a.push(l);
        } else if ang_diff_deg(o, axis + 90.0) < 30.0 {
            class_b.push(l);
        }
    }
    if class_a.len() < 2 || class_b.len() < 2 {
        return Vec::new();
    }

    let min_gap = 0.10 * (w.min(h)) as f32;
    let margin = 0.12 * diag;
    let mut out = Vec::new();
    for i in 0..class_a.len() {
        for j in i + 1..class_a.len() {
            if (class_a[i].rho - class_a[j].rho).abs() < min_gap {
                continue;
            }
            for k in 0..class_b.len() {
                for m in k + 1..class_b.len() {
                    if (class_b[k].rho - class_b[m].rho).abs() < min_gap {
                        continue;
                    }
                    let (a1, a2, b1, b2) = (class_a[i], class_a[j], class_b[k], class_b[m]);
                    let corners = [
                        a1.intersect(&b1),
                        a1.intersect(&b2),
                        a2.intersect(&b2),
                        a2.intersect(&b1),
                    ];
                    let pts: Vec<P> = match corners.iter().map(|c| *c).collect::<Option<Vec<P>>>() {
                        Some(p) => p,
                        None => continue,
                    };
                    if pts.iter().any(|p| {
                        p.x < -margin
                            || p.y < -margin
                            || p.x > w as f32 + margin
                            || p.y > h as f32 + margin
                    }) {
                        continue;
                    }
                    out.push(Quad::from_unordered([pts[0], pts[1], pts[2], pts[3]]));
                    if out.len() >= cfg.max_candidates {
                        return out;
                    }
                }
            }
        }
    }
    out
}

/// Ricerca locale: ogni lato scorre parallelo a sé stesso (±15% del lato
/// corto) e resta dove il punteggio è massimo; gli angoli sono ricalcolati
/// come intersezione con i lati adiacenti.
fn optimize_sides(q: &Quad, img: &Gray, cfg: &DetectConfig, scene: (f32, f32)) -> Quad {
    let mut best = *q;
    let mut best_s = score_quad(q, img, cfg, scene);
    let range = (img.w.min(img.h) as f32 * 0.15) as i32;
    for _ in 0..2 {
        for side in 0..4 {
            let base = best;
            let c = base.corners();
            let (a, b) = (c[side], c[(side + 1) % 4]);
            let prev = Line::from_points(c[(side + 3) % 4], a);
            let next = Line::from_points(b, c[(side + 2) % 4]);
            let d = b.sub(a);
            let mut n = P::new(-d.y, d.x).normalized();
            if n.dot(a.lerp(b, 0.5).sub(base.center())) < 0.0 {
                n = n.mul(-1.0);
            }
            for step in -range..=range {
                if step == 0 {
                    continue;
                }
                let off = n.mul(step as f32);
                let moved = Line::from_points(a.add(off), b.add(off));
                let (Some(na), Some(nb)) = (moved.intersect(&prev), moved.intersect(&next)) else {
                    continue;
                };
                let mut cc = c;
                cc[side] = na;
                cc[(side + 1) % 4] = nb;
                let cand = Quad::new(cc[0], cc[1], cc[2], cc[3]);
                if !cand.is_convex() {
                    continue;
                }
                let s = score_quad(&cand, img, cfg, scene);
                if s > best_s {
                    best_s = s;
                    best = cand;
                }
            }
        }
    }
    best
}

fn ang_diff_deg(a: f32, b: f32) -> f32 {
    let mut d = (a - b).abs() % 180.0;
    if d > 90.0 {
        d = 180.0 - d;
    }
    d
}

// ---------------------------------------------------------------------------
// Ipotesi "regione chiusa dai bordi"
// ---------------------------------------------------------------------------

fn region_candidate(thick: &[bool], w: usize, h: usize, expand: f32) -> Option<Quad> {
    // Componenti connesse di "non bordo": il foglio è la più grande che non
    // tocca i margini dell'immagine.
    let mut labels = vec![0u32; w * h];
    let mut best_area = 0usize;
    let mut best_pts: Vec<P> = Vec::new();
    let mut next = 0u32;
    let mut queue: Vec<usize> = Vec::new();
    for start in 0..w * h {
        if labels[start] != 0 || thick[start] {
            continue;
        }
        next += 1;
        queue.clear();
        queue.push(start);
        labels[start] = next;
        let mut area = 0usize;
        let mut touches = 0usize;
        let mut pts = Vec::new();
        let mut head = 0usize;
        while head < queue.len() {
            let idx = queue[head];
            head += 1;
            let x = idx % w;
            let y = idx / w;
            area += 1;
            if area % 7 == 0 {
                pts.push(P::new(x as f32, y as f32));
            }
            if x == 0 || y == 0 || x == w - 1 || y == h - 1 {
                touches += 1;
            }
            let push = |nx: usize, ny: usize, labels: &mut Vec<u32>, queue: &mut Vec<usize>| {
                let j = ny * w + nx;
                if labels[j] == 0 && !thick[j] {
                    labels[j] = next;
                    queue.push(j);
                }
            };
            if x > 0 {
                push(x - 1, y, &mut labels, &mut queue);
            }
            if x + 1 < w {
                push(x + 1, y, &mut labels, &mut queue);
            }
            if y > 0 {
                push(x, y - 1, &mut labels, &mut queue);
            }
            if y + 1 < h {
                push(x, y + 1, &mut labels, &mut queue);
            }
        }
        let border_tol = ((w + h) as f32 * 0.12) as usize;
        if touches <= border_tol && area > best_area {
            best_area = area;
            best_pts = pts;
        }
    }
    if best_pts.len() < 8 || best_area < (w * h) / 60 {
        return None;
    }
    let hull = convex_hull(&best_pts);
    let rect = min_area_rect(&hull);
    let q = Quad::from_unordered(rect);
    // La regione è stata erosa dalla chiusura dei bordi: la si riespande.
    if expand <= 0.0 {
        return Some(q);
    }
    let c = q.center();
    let grow = |p: P| {
        let d = p.sub(c);
        let n = d.norm().max(1.0);
        c.add(d.mul((n + expand) / n))
    };
    Some(Quad::new(grow(q.tl), grow(q.tr), grow(q.br), grow(q.bl)))
}

/// Ingrandisce il quadrilatero attorno al centro di `frac`.
fn grow_quad(q: &Quad, frac: f32) -> Quad {
    let c = q.center();
    let grow = |p: P| {
        let d = p.sub(c);
        c.add(d.mul(1.0 + frac))
    };
    Quad::new(grow(q.tl), grow(q.tr), grow(q.br), grow(q.bl))
}

/// Riquadro (in coordinate dell'immagine di lavoro) che racchiude l'inchiostro.
fn ink_bbox(work: &Gray) -> Option<(f32, f32, f32, f32)> {
    let flat = illum::flatten(work, 1.0);
    let bin = binarize::binarize_auto(&flat, 0.03);
    let (w, h) = (bin.w, bin.h);
    let mut minx = w;
    let mut miny = h;
    let mut maxx = 0usize;
    let mut maxy = 0usize;
    let mut found = 0usize;
    let mut seen = vec![false; w * h];
    let mut queue: Vec<usize> = Vec::new();
    for start in 0..w * h {
        if seen[start] || bin.data[start] != 0 {
            continue;
        }
        queue.clear();
        queue.push(start);
        seen[start] = true;
        let mut cx0 = w;
        let mut cy0 = h;
        let mut cx1 = 0usize;
        let mut cy1 = 0usize;
        let mut count = 0usize;
        let mut head = 0;
        while head < queue.len() {
            let idx = queue[head];
            head += 1;
            let x = idx % w;
            let y = idx / w;
            cx0 = cx0.min(x);
            cx1 = cx1.max(x);
            cy0 = cy0.min(y);
            cy1 = cy1.max(y);
            count += 1;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let nx = x as i32 + dx;
                    let ny = y as i32 + dy;
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                        continue;
                    }
                    let j = ny as usize * w + nx as usize;
                    if !seen[j] && bin.data[j] == 0 {
                        seen[j] = true;
                        queue.push(j);
                    }
                }
            }
        }
        // Solo componenti compatibili con caratteri o parole: puntini, cavi,
        // ombre e bordi dell'immagine non devono allargare il riquadro.
        let cw = cx1 - cx0 + 1;
        let ch = cy1 - cy0 + 1;
        let touches_border = cx0 <= 1 || cy0 <= 1 || cx1 + 2 >= w || cy1 + 2 >= h;
        if !touches_border && count >= 10 && ch >= 3 && ch <= h / 6 && cw <= w / 2 {
            minx = minx.min(cx0);
            miny = miny.min(cy0);
            maxx = maxx.max(cx1);
            maxy = maxy.max(cy1);
            found += 1;
        }
    }
    if found < 8 {
        return None;
    }
    Some((
        minx as f32,
        miny as f32,
        maxx as f32,
        maxy as f32,
    ))
}

// ---------------------------------------------------------------------------
// Ipotesi "regione del testo"
// ---------------------------------------------------------------------------

/// Rettangolo che racchiude i caratteri, espanso per includere i margini.
///
/// È il ripiego quando il foglio non ha bordi contrastati (carta bianca su
/// piano chiaro): il contenuto utile è comunque il testo, e il ritaglio sui
/// caratteri evita di includere la scrivania.
fn text_region_candidate(work: &Gray, ink: (f32, f32, f32, f32)) -> Option<Quad> {
    let (x0, y0, x1, y1) = ink;
    let bw = x1 - x0;
    let bh = y1 - y0;
    if bw < work.w as f32 * 0.2 || bh < work.h as f32 * 0.15 {
        return None;
    }
    // Margine tipico attorno al testo (circa il 5% del blocco).
    let pad_x = (bw * 0.05).max(4.0);
    let pad_y = (bh * 0.05).max(4.0);
    let x0 = (x0 - pad_x).clamp(0.0, work.w as f32 - 1.0);
    let y0 = (y0 - pad_y).clamp(0.0, work.h as f32 - 1.0);
    let x1 = (x1 + pad_x).clamp(0.0, work.w as f32 - 1.0);
    let y1 = (y1 + pad_y).clamp(0.0, work.h as f32 - 1.0);
    Some(Quad::new(
        P::new(x0, y0),
        P::new(x1, y0),
        P::new(x1, y1),
        P::new(x0, y1),
    ))
}

/// Rilevamento per **sottrazione dello sfondo**.
///
/// Con una videocamera fissa (desk scanner) il piano è sempre lo stesso: se si
/// conosce l'immagine del piano vuoto, la pagina è semplicemente ciò che
/// cambia. È il metodo più preciso e più veloce disponibile in questo scenario
/// — nessuna soglia di luminanza, nessuna ipotesi geometrica — e non soffre
/// dei ritagli instabili tipici delle euristiche sul colore.
pub fn detect_with_background(frame: &Gray, background: &Gray) -> Option<Detection> {
    if frame.w != background.w || frame.h != background.h {
        return None;
    }
    let (small_f, scale) = scannio_core::image::downscale_to(frame, 700);
    let bg_small = scannio_core::image::resize_area(background, small_f.w, small_f.h);
    let (w, h) = (small_f.w, small_f.h);

    // Differenza assoluta, con soglia che ignora il rumore del sensore.
    let mut mask = Gray::new(w, h, 0);
    for i in 0..w * h {
        let d = (small_f.data[i] as i32 - bg_small.data[i] as i32).abs();
        mask.data[i] = if d > 18 { 255 } else { 0 };
    }
    let closed = scannio_core::image::erode(&scannio_core::image::dilate(&mask, 3), 3);

    // Componente più grande.
    let mut seen = vec![false; w * h];
    let mut queue: Vec<usize> = Vec::new();
    let mut best_area = 0usize;
    let mut best_pts: Vec<P> = Vec::new();
    for start in 0..w * h {
        if seen[start] || closed.data[start] == 0 {
            continue;
        }
        queue.clear();
        queue.push(start);
        seen[start] = true;
        let mut area = 0usize;
        let mut pts: Vec<P> = Vec::new();
        let mut head = 0;
        while head < queue.len() {
            let idx = queue[head];
            head += 1;
            let x = idx % w;
            let y = idx / w;
            area += 1;
            if area % 4 == 0 {
                pts.push(P::new(x as f32, y as f32));
            }
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let nx = x as i32 + dx;
                    let ny = y as i32 + dy;
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                        continue;
                    }
                    let j = ny as usize * w + nx as usize;
                    if !seen[j] && closed.data[j] != 0 {
                        seen[j] = true;
                        queue.push(j);
                    }
                }
            }
        }
        if area > best_area {
            best_area = area;
            best_pts = pts;
        }
    }
    let area_frac = best_area as f32 / (w * h) as f32;
    if best_pts.len() < 8 || area_frac < 0.05 {
        return None;
    }

    let hull = convex_hull(&best_pts);
    let quad_small = polygon_to_quad(&hull, area_frac, w, h)?;
    let back = |p: P| P::new(p.x / scale, p.y / scale);
    let quad = Quad::new(
        back(quad_small.tl),
        back(quad_small.tr),
        back(quad_small.br),
        back(quad_small.bl),
    );
    // Punteggio: area credibile e forma convessa; la sottrazione è di per sé
    // molto affidabile, quindi si parte da una base alta.
    let score = (0.70 + 0.25 * area_frac.min(1.0)).clamp(0.0, 0.98);
    Some(Detection {
        quad,
        confidence: score,
        method: Method::Background,
    })
}

/// Approssima un contorno convesso a quattro vertici (Douglas-Peucker adattivo).
fn polygon_to_quad(hull: &[P], area_frac: f32, w: usize, h: usize) -> Option<Quad> {
    if hull.len() < 4 {
        return None;
    }
    let mut closed = hull.to_vec();
    closed.push(hull[0]);
    let perimeter: f32 = (0..hull.len())
        .map(|i| hull[i].dist(hull[(i + 1) % hull.len()]))
        .sum();
    let mut eps = perimeter * 0.006;
    for _ in 0..12 {
        let approx = simplify_polyline(&closed, eps);
        let unique = approx.len().saturating_sub(1);
        if unique == 4 {
            let q = Quad::from_unordered([approx[0], approx[1], approx[2], approx[3]]);
            if q.is_convex() && q.area() > 0.05 * (w * h) as f32 {
                return Some(q);
            }
        }
        if unique < 4 {
            break;
        }
        eps *= 1.4;
    }
    let rect = min_area_rect(hull);
    let q = Quad::from_unordered(rect);
    if q.is_convex() && area_frac > 0.05 {
        Some(q)
    } else {
        None
    }
}

/// Quadrilatero della regione "carta" (la parte più chiara e compatta).
///
/// Usato anche per un secondo ritaglio dopo la rettifica prospettica, quando
/// l'inquadratura include ancora una striscia di scrivania.
pub fn paper_quad(gray: &Gray) -> Option<Quad> {
    let white = scannio_core::image::percentile(gray, 97.0) as f32;
    if white < 140.0 {
        return None;
    }
    bright_candidate_at(gray, (white - 30.0).clamp(40.0, 250.0))
}

// ---------------------------------------------------------------------------
// Ipotesi "carta chiara"
// ---------------------------------------------------------------------------

/// Il foglio è la regione più luminosa e compatta dell'inquadratura.
///
/// Su un desk scanner il foglio bianco è quasi sempre l'oggetto più chiaro:
/// questa ipotesi funziona anche quando i bordi sono a basso contrasto, caso in
/// cui Hough e regioni chiuse falliscono. Non usa i bordi, quindi ha un
/// punteggio a priori corretto solo dalla plausibilità geometrica.
fn bright_candidate_at(work: &Gray, thr: f32) -> Option<Quad> {
    let (w, h) = (work.w, work.h);
    let (hull, (bx0, by0, bx1, by1)) = bright_region(work, thr)?;
    let (bw, bh) = ((bx1 - bx0) as f32, (by1 - by0) as f32);
    let pad = (bw.min(bh) * 0.01).max(2.0);
    let padded = |p: P| {
        P::new(
            (p.x - pad).clamp(0.0, w as f32 - 1.0),
            (p.y - pad).clamp(0.0, h as f32 - 1.0),
        )
    };

    // Il quadrilatero viene approssimato dal contorno della regione: un foglio
    // fotografato è un quadrilatero, non un rettangolo allineato agli assi.
    // L'approssimazione poligonale (Douglas-Peucker) recupera i quattro angoli
    // e quindi corregge anche la prospettiva, non solo il ritaglio.
    if hull.len() >= 4 {
        let mut closed = hull.clone();
        closed.push(hull[0]);
        let perimeter: f32 = (0..hull.len())
            .map(|i| hull[i].dist(hull[(i + 1) % hull.len()]))
            .sum();
        let mut eps = perimeter * 0.008;
        for _ in 0..10 {
            let approx = simplify_polyline(&closed, eps);
            // Il poligono chiuso restituisce il primo punto anche in coda.
            let unique = approx.len().saturating_sub(1);
            if unique == 4 {
                let q = Quad::from_unordered([approx[0], approx[1], approx[2], approx[3]]);
                if q.is_convex() && q.area() > (bw * bh) * 0.75 {
                    return Some(Quad::new(padded(q.tl), padded(q.tr), padded(q.br), padded(q.bl)));
                }
            }
            if unique < 4 {
                break;
            }
            eps *= 1.5;
        }
    }

    let q = Quad::new(
        P::new((bx0 as f32 - pad).max(0.0), (by0 as f32 - pad).max(0.0)),
        P::new((bx1 as f32 + pad).min(w as f32 - 1.0), (by0 as f32 - pad).max(0.0)),
        P::new((bx1 as f32 + pad).min(w as f32 - 1.0), (by1 as f32 + pad).min(h as f32 - 1.0)),
        P::new((bx0 as f32 - pad).max(0.0), (by1 as f32 + pad).min(h as f32 - 1.0)),
    );
    Some(q)
}

/// Regione chiara più grande sopra la soglia `thr`, dopo una chiusura:
/// inviluppo convesso e riquadro `(x0, y0, x1, y1)`. `None` se non sembra
/// un blocco di carta (troppo piccola, sottile o frastagliata).
fn bright_region(work: &Gray, thr: f32) -> Option<(Vec<P>, (usize, usize, usize, usize))> {
    let (w, h) = (work.w, work.h);
    let mut mask = Gray::new(w, h, 0);
    for i in 0..w * h {
        if work.data[i] as f32 >= thr {
            mask.data[i] = 255;
        }
    }
    // Chiusura: unisce i caratteri al fondo pagina.
    let closed = scannio_core::image::erode(&scannio_core::image::dilate(&mask, 3), 3);

    let mut seen = vec![false; w * h];
    let mut best_area = 0usize;
    let mut bx0 = 0usize;
    let mut by0 = 0usize;
    let mut bx1 = 0usize;
    let mut by1 = 0usize;
    let mut best_pts: Vec<P> = Vec::new();
    let mut queue: Vec<usize> = Vec::new();
    for start in 0..w * h {
        if seen[start] || closed.data[start] == 0 {
            continue;
        }
        queue.clear();
        queue.push(start);
        seen[start] = true;
        let mut area = 0usize;
        let mut x0 = w;
        let mut y0 = h;
        let mut x1 = 0usize;
        let mut y1 = 0usize;
        let mut pts: Vec<P> = Vec::new();
        let mut head = 0;
        while head < queue.len() {
            let idx = queue[head];
            head += 1;
            let x = idx % w;
            let y = idx / w;
            area += 1;
            if area % 5 == 0 {
                pts.push(P::new(x as f32, y as f32));
            }
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let nx = x as i32 + dx;
                    let ny = y as i32 + dy;
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                        continue;
                    }
                    let j = ny as usize * w + nx as usize;
                    if !seen[j] && closed.data[j] != 0 {
                        seen[j] = true;
                        queue.push(j);
                    }
                }
            }
        }
        if area > best_area {
            best_area = area;
            bx0 = x0;
            by0 = y0;
            bx1 = x1;
            by1 = y1;
            best_pts = pts;
        }
    }
    if best_area < (w * h) / 12 {
        return None;
    }
    let bw = (bx1 - bx0) as f32;
    let bh = (by1 - by0) as f32;
    if bw < w as f32 * 0.25 || bh < h as f32 * 0.25 {
        return None;
    }
    // Rapporto di riempimento: un foglio è un blocco pieno, non una macchia.
    let fill = best_area as f32 / (bw * bh).max(1.0);
    if fill < 0.45 {
        return None;
    }
    Some((convex_hull(&best_pts), (bx0, by0, bx1, by1)))
}

/// Rilevamento di un **libro aperto**. I bordi alto e basso di uno spread
/// non sono rette (scendono verso la piega), quindi Hough e lo scorrimento
/// dei lati inclinerebbero il quadrilatero. Qui si usano i quattro angoli
/// esterni della regione carta: l'inviluppo convesso ignora l'avvallamento
/// della piega, e la curvatura residua la corregge il dewarp per pagina.
/// La soglia della regione si sceglie col punteggio a contrasto orientato.
pub fn detect_spread(gray: &Gray, cfg: &DetectConfig) -> Option<Detection> {
    if let Some(s) = crate::spread::detect_spread_detailed(gray, cfg) {
        return Some(Detection {
            quad: s.quad,
            confidence: s.confidence,
            method: Method::Paper,
        });
    }
    detect_spread_legacy(gray, cfg)
}

fn detect_spread_legacy(gray: &Gray, cfg: &DetectConfig) -> Option<Detection> {
    let (small, scale) = downscale_to(gray, cfg.max_side);
    let work = gaussian_blur(&median3(&small), 1.1);
    let (w, h) = (work.w, work.h);
    let white = scannio_core::image::percentile(&work, 97.0) as f32;
    if white < 140.0 {
        return None;
    }
    let otsu = scannio_core::image::otsu_threshold(&work) as f32;
    let scene = (white, scannio_core::image::percentile(&work, 50.0) as f32);
    let (lo, hi) = (otsu.min(white - 40.0).max(40.0), white - 10.0);
    let best = (0..6)
        .into_par_iter()
        .filter_map(|i| {
            let (hull, _) = bright_region(&work, lo + (hi - lo) * i as f32 / 5.0)?;
            let ext = |f: &dyn Fn(&P) -> f32| *hull.iter().max_by(|a, b| f(a).partial_cmp(&f(b)).unwrap()).unwrap();
            let q = Quad::new(
                ext(&|p| -(p.x + p.y)),
                ext(&|p| p.x - p.y),
                ext(&|p| p.x + p.y),
                ext(&|p| p.y - p.x),
            );
            let area = q.area() / (w * h) as f32;
            if !q.is_convex() || area < cfg.min_area_frac || area > cfg.max_area_frac {
                return None;
            }
            Some((score_quad(&q, &work, cfg, scene), q))
        })
        .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap())?;
    let back = |p: P| P::new(p.x / scale, p.y / scale);
    let q = best.1;
    Some(Detection {
        quad: Quad::new(back(q.tl), back(q.tr), back(q.br), back(q.bl)),
        confidence: best.0,
        method: Method::Paper,
    })
}

// ---------------------------------------------------------------------------
// Punteggio
// ---------------------------------------------------------------------------

/// Punteggio di un quadrilatero sull'immagine di lavoro (sfocata).
///
/// Il termine principale è il **contrasto orientato**: lungo ogni lato si
/// confronta la luminanza appena dentro e appena fuori. Il bordo di un foglio
/// ha un salto con segno costante per tutta la lunghezza; un lato che taglia
/// la carta (dentro ≈ fuori) o che passa sulla scrivania no. È molto più
/// selettivo della sola copertura dei bordi, che premia anche righe di testo,
/// tabelle e cavi.
fn score_quad(q: &Quad, img: &Gray, cfg: &DetectConfig, scene: (f32, f32)) -> f32 {
    let (w, h) = (img.w as f32, img.h as f32);
    let area_frac = q.area() / (w * h);
    let c = q.center();
    // Campioni (lato, dentro, fuori, punto, normale) lungo il perimetro.
    let mut samples_all: Vec<(usize, f32, f32, P, P)> = Vec::with_capacity(640);
    let off = 3.0f32.max(w.max(h) * 0.005);
    let mut totals = [0u32; 4];
    let inside_img = |p: P| p.x >= 1.0 && p.y >= 1.0 && p.x < w - 2.0 && p.y < h - 2.0;
    for (i, (a, b)) in q.edges().iter().enumerate() {
        let d = b.sub(*a);
        let len = d.norm();
        if len < 8.0 {
            return 0.0;
        }
        let mut n = P::new(-d.y / len, d.x / len);
        if n.dot(a.lerp(*b, 0.5).sub(c)) < 0.0 {
            n = n.mul(-1.0);
        }
        let samples = (len / 3.0).clamp(12.0, 160.0) as usize;
        for s in 0..samples {
            let t = 0.08 + 0.84 * (s as f32 + 0.5) / samples as f32;
            let p = a.lerp(*b, t);
            let (pi, po) = (p.sub(n.mul(off)), p.add(n.mul(off)));
            totals[i] += 1;
            if !inside_img(pi) {
                continue;
            }
            // Fuori campo il valore esterno manca (NaN): il lato coincide
            // con il bordo dell'inquadratura.
            let vout = if inside_img(po) { bilinear_gray(img, po.x, po.y, 0) as f32 } else { f32::NAN };
            samples_all.push((i, bilinear_gray(img, pi.x, pi.y, 0) as f32, vout, p, n));
        }
    }
    // Livello della carta: mediana dei campioni interni. Un lato che poggia
    // su una seconda superficie (scrivania fra foglio e tavolo) ha un salto
    // netto ma dentro non c'è carta: lì il campione interno è più scuro.
    let mut ins: Vec<f32> = samples_all.iter().map(|s| s.1).collect();
    let mut outs: Vec<f32> = samples_all.iter().map(|s| s.2).filter(|v| !v.is_nan()).collect();
    let mid = |v: &mut Vec<f32>| {
        if v.is_empty() {
            return 0.0;
        }
        let k = v.len() / 2;
        *v.select_nth_unstable_by(k, |a, b| a.partial_cmp(b).unwrap()).1
    };
    let (paper, ground) = (mid(&mut ins), mid(&mut outs));
    // Tolleranza legata al contrasto reale: su scrivania chiara la carta
    // differisce dal piano di pochi livelli e la soglia deve seguirla, senza
    // però accettare riflessi sulla scrivania in legno come carta.
    let tol = 15f32.max(0.32 * (paper - ground).abs());
    // Per lato: (positivi, negativi, validi, campioni).
    let mut stats = [(0u32, 0u32, 0u32, 0u32); 4];
    // Per lato sul bordo dell'inquadratura: (campioni, con carta dentro).
    let mut border = [(0u32, 0u32); 4];
    let mut sum_diff = 0f32;
    for (i, st) in stats.iter_mut().enumerate() {
        st.3 = totals[i];
    }
    let border_tol = 15f32.max(0.5 * (scene.0 - scene.1));
    for &(i, vin, vout, p, n) in &samples_all {
        if vout.is_nan() {
            border[i].0 += 1;
            if scene.0 - vin <= border_tol {
                border[i].1 += 1;
            }
            continue;
        }
        let diff = vin - vout;
        let st = &mut stats[i];
        st.2 += 1;
        sum_diff += diff;
        if (vin - paper).abs() > tol {
            continue;
        }
        // Una riga di testo (o un filetto) dà lo stesso salto del bordo, ma
        // fra una riga e l'altra si torna verso la carta: il salto deve
        // reggere per almeno metà fino a 5 offset, anche sul campione più
        // chiaro (più scuro se la carta è scura). Così vince il bordo esterno.
        // Campioni lontani solo dove serve, fermandosi al primo che cede.
        let holds = |ok: &dyn Fn(f32) -> bool| {
            (2..=5).all(|k| {
                let pf = p.add(n.mul(k as f32 * off));
                !inside_img(pf) || ok(vin - bilinear_gray(img, pf.x, pf.y, 0) as f32)
            })
        };
        if diff > 10.0 && holds(&|d| d > (0.5 * diff).max(10.0)) {
            st.0 += 1;
        } else if diff < -10.0 && holds(&|d| d < (0.5 * diff).min(-10.0)) {
            st.1 += 1;
        }
    }
    // Polarità: di solito la carta è più chiara del piano, ma si accetta
    // anche il caso opposto purché coerente su tutti i lati.
    let pos: u32 = stats.iter().map(|s| s.0).sum();
    let neg: u32 = stats.iter().map(|s| s.1).sum();
    let valid: u32 = stats.iter().map(|s| s.2).sum();
    let mut supports = [0f32; 4];
    for (i, s) in stats.iter().enumerate() {
        supports[i] = if s.2 * 10 < s.3 * 3 {
            // Lato sul bordo dell'inquadratura: vale solo se taglia la
            // carta (foglio che esce dal campo), non la scrivania.
            let (n, ok) = border[i];
            if n * 10 < s.3 * 3 {
                0.0
            } else {
                0.8 * ok as f32 / n as f32
            }
        } else {
            (if pos >= neg { s.0 } else { s.1 }) as f32 / s.2 as f32
        };
    }
    let mean = supports.iter().sum::<f32>() / 4.0;
    let min = supports.iter().copied().fold(1.0f32, f32::min);
    let edge = 0.7 * mean + 0.3 * min;
    let contrast = if valid > 0 {
        ((sum_diff / valid as f32).abs() / 40.0).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Forma: angoli vicini a 90°, proporzioni plausibili, area.
    let corners = q.corners();
    let mut angle_score = 0.0f32;
    for i in 0..4 {
        let a = corners[(i + 3) % 4].sub(corners[i]);
        let b = corners[(i + 1) % 4].sub(corners[i]);
        let mut ang = a.dot(b).atan2(a.cross(b).abs()).to_degrees();
        if ang < 0.0 {
            ang += 180.0;
        }
        angle_score += (1.0 - ((ang - 90.0).abs() / 22.0)).clamp(0.0, 1.0);
    }
    angle_score /= 4.0;
    // Camera dall'alto: i lati opposti sono quasi paralleli. Un lato che
    // segue una piega o il bordo di un'altra superficie diverge.
    let dir = |a: P, b: P| {
        let d = b.sub(a);
        d.y.atan2(d.x).to_degrees().rem_euclid(180.0)
    };
    let par_dev = ang_diff_deg(dir(corners[0], corners[1]), dir(corners[3], corners[2]))
        .max(ang_diff_deg(dir(corners[0], corners[3]), dir(corners[1], corners[2])));
    let parallel = (1.0 - par_dev / 15.0).clamp(0.0, 1.0);
    let (qw, qh) = q.size_estimate();
    let aspect = (qw / qh.max(1.0)).clamp(0.05, 20.0);
    let aspect_score = if (0.4..=2.5).contains(&aspect) { 1.0 } else { 0.4 };
    let t = (area_frac - cfg.min_area_frac) / (0.9 - cfg.min_area_frac).max(0.01);
    let area_score = 0.6 + 0.4 * t.clamp(0.0, 1.0);

    (0.55 * edge
        + 0.12 * contrast
        + 0.08 * angle_score
        + 0.1 * parallel
        + 0.05 * aspect_score
        + 0.1 * area_score)
        .clamp(0.0, 1.0)
}

pub fn point_in_poly(poly: &[P], p: P) -> bool {
    let mut inside = false;
    let n = poly.len();
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (poly[i].x, poly[i].y);
        let (xj, yj) = (poly[j].x, poly[j].y);
        if ((yi > p.y) != (yj > p.y))
            && (p.x < (xj - xi) * (p.y - yi) / (yj - yi + f32::EPSILON) + xi)
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

// ---------------------------------------------------------------------------
// Raffinamento ai bordi a piena risoluzione
// ---------------------------------------------------------------------------

/// Rifitta ogni lato sui gradienti dell'immagine originale.
pub fn refine_quad(gray: &Gray, quad: &Quad, max_side: usize) -> Quad {
    // Lavora a risoluzione ridotta ma più fine della ricerca (2x rispetto a max_side).
    let (img, scale) = downscale_to(gray, (max_side * 2).min(1800));
    let img = gaussian_blur(&img, 0.8);
    let (gx, gy) = sobel(&img);
    let (w, h) = (img.w, img.h);

    let sc = |p: P| P::new(p.x * scale, p.y * scale);
    let mut corners: Vec<P> = quad.corners().iter().map(|p| sc(*p)).collect();

    for _ in 0..2 {
        let mut lines: Vec<Line> = Vec::with_capacity(4);
        for i in 0..4 {
            let a = corners[i];
            let b = corners[(i + 1) % 4];
            lines.push(fit_side(&gx, &gy, w, h, a, b).unwrap_or_else(|| Line::from_points(a, b)));
        }
        for i in 0..4 {
            let l1 = lines[i];
            let l2 = lines[(i + 1) % 4];
            match l1.intersect(&l2) {
                Some(p)
                    if p.x.is_finite()
                        && p.y.is_finite()
                        && p.x > -0.25 * w as f32
                        && p.y > -0.25 * h as f32
                        && p.x < 1.25 * w as f32
                        && p.y < 1.25 * h as f32 =>
                {
                    corners[(i + 1) % 4] = p;
                }
                _ => return *quad,
            }
        }
    }

    let unsc = |p: P| P::new(p.x / scale, p.y / scale);
    Quad::new(
        unsc(corners[0]),
        unsc(corners[1]),
        unsc(corners[2]),
        unsc(corners[3]),
    )
}

/// Cerca i punti di bordo lungo il lato e rifitta la retta in modo robusto.
fn fit_side(gx: &[f32], gy: &[f32], w: usize, h: usize, a: P, b: P) -> Option<Line> {
    let base = Line::from_points(a, b);
    let normal = base.normal();
    let len = a.dist(b);
    let samples = (len / 2.0).clamp(40.0, 400.0) as usize;
    let tol = 4.0f32;
    let mut pts: Vec<P> = Vec::new();

    for i in 0..=samples {
        let t = i as f32 / samples as f32;
        let p0 = a.lerp(b, t);
        let mut best = 0.0f32;
        let mut best_p = None;
        for k in 0..=(tol * 2.0) as i32 {
            let off = k as f32 - tol;
            let p = p0.add(normal.mul(off));
            let xi = p.x.round() as i32;
            let yi = p.y.round() as i32;
            if xi < 1 || yi < 1 || xi >= w as i32 - 1 || yi >= h as i32 - 1 {
                continue;
            }
            let idx = yi as usize * w + xi as usize;
            let (ex, ey) = (gx[idx], gy[idx]);
            let m = (ex * ex + ey * ey).sqrt();
            if m < 12.0 {
                continue;
            }
            let g_dir = P::new(ex, ey).normalized();
            if g_dir.dot(normal).abs() < 0.86 {
                continue;
            }
            if m > best {
                best = m;
                best_p = Some(p);
            }
        }
        if let Some(p) = best_p {
            pts.push(p);
        }
    }
    if pts.len() < 8 {
        return None;
    }
    let l = fit_line_ransac(&pts, 120, 1.6)?;
    let inliers = pts.iter().filter(|p| l.distance_to(**p) <= 2.0).count();
    if inliers * 3 < pts.len() {
        return None;
    }
    Some(l)
}

// ---------------------------------------------------------------------------
// Utility su maschere
// ---------------------------------------------------------------------------

fn percentile_f32(v: &[f32], p: f32) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    // Selezione in O(n) invece dell'ordinamento completo.
    let mut tmp: Vec<f32> = v.to_vec();
    let idx = (((p / 100.0) * (tmp.len() - 1) as f32).round() as usize).min(tmp.len() - 1);
    *tmp.select_nth_unstable_by(idx, |a, b| a.partial_cmp(b).unwrap()).1
}

/// Tiene solo le catene di bordo lunghe e sottili. Le parole, sfocate alla
/// risoluzione di lavoro, diventano macchie dense di bordi che altrimenti
/// dominano l'accumulatore di Hough; i lati del foglio sono linee lunghe con
/// pochi pixel per unità di lunghezza.
fn long_thin_edges(edges: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mask = Gray::from_vec(w, h, edges.iter().map(|&e| if e { 0 } else { 255 }).collect());
    let (labels, comps) = binarize::label_components(&mask);
    let min_len = (w.min(h) as f32 * 0.12) as usize;
    let keep: Vec<bool> = comps
        .iter()
        .map(|c| {
            let long = (c[2] - c[0]).max(c[3] - c[1]) + 1;
            long >= min_len && c[4] <= long * 3
        })
        .collect();
    labels.iter().map(|&l| l != 0 && keep[l as usize - 1]).collect()
}

fn hysteresis_mask(mag: &[f32], w: usize, h: usize, low: f32, high: f32) -> Vec<bool> {
    let mut strong = vec![false; w * h];
    let mut weak = vec![false; w * h];
    for i in 0..w * h {
        if mag[i] >= high {
            strong[i] = true;
        } else if mag[i] >= low {
            weak[i] = true;
        }
    }
    let mut stack: Vec<usize> = (0..w * h).filter(|&i| strong[i]).collect();
    while let Some(i) = stack.pop() {
        let x = (i % w) as i32;
        let y = (i / w) as i32;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let nx = x + dx;
                let ny = y + dy;
                if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                    continue;
                }
                let j = ny as usize * w + nx as usize;
                if weak[j] && !strong[j] {
                    strong[j] = true;
                    stack.push(j);
                }
            }
        }
    }
    strong
}

fn dilate_bool(mask: &[bool], w: usize, h: usize, r: usize) -> Vec<bool> {
    // Riusa la dilatazione su Gray: semplice e sufficiente alle dimensioni di lavoro.
    let mut g = Gray::new(w, h, 0);
    for (i, &m) in mask.iter().enumerate() {
        if m {
            g.data[i] = 255;
        }
    }
    let d = dilate(&g, r);
    d.data.iter().map(|&v| v > 127).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use scannio_core::geom::H;

    /// Costruisce una scena sintetica: foglio bianco con righe di testo su un
    /// piano scuro, visto in prospettiva.
    pub fn synthetic_scene() -> (Gray, Quad) {
        let (sw, sh) = (1000usize, 750usize);
        // Documento: 700x1000 (A4 verticale) con testo.
        let mut page = Gray::new(700, 1000, 245);
        for line in 0..45 {
            let y = 60 + line * 20;
            let wdt = 380 + (line * 37 % 240);
            for yy in y..y + 8 {
                for xx in 50..50 + wdt {
                    page.set(xx, yy, 35);
                }
            }
        }
        let quad = Quad::new(
            P::new(180.0, 90.0),
            P::new(760.0, 150.0),
            P::new(700.0, 690.0),
            P::new(120.0, 620.0),
        );
        let h = H::from_quad_to_quad(
            &[
                P::new(0.0, 0.0),
                P::new(page.w as f32, 0.0),
                P::new(page.w as f32, page.h as f32),
                P::new(0.0, page.h as f32),
            ],
            &quad.corners(),
        )
        .unwrap();
        let warped = scannio_core::image::warp_gray(
            &page,
            &h,
            sw,
            sh,
            scannio_core::image::Fill::Value(40),
        );
        // Sfondo con gradiente e rumore.
        let mut scene = warped;
        for y in 0..sh {
            for x in 0..sw {
                if point_in_poly(&quad.poly(), P::new(x as f32, y as f32)) {
                    continue;
                }
                let v = 30.0 + 40.0 * (x as f32 / sw as f32) + 10.0 * ((y as f32) / 60.0).sin();
                scene.set(x, y, v.clamp(0.0, 255.0) as u8);
            }
        }
        (scene, quad)
    }

    /// Foglio bianco su scrivania chiara con la prima riga di testo vicina
    /// al bordo alto: il lato deve stare sul bordo carta, non sulla riga.
    #[test]
    fn prefers_paper_edge_over_first_text_line() {
        let (w, h) = (520usize, 390usize);
        let mut scene = Gray::new(w, h, 0);
        for y in 0..h {
            for x in 0..w {
                let desk = 170.0 + 30.0 * (x as f32 / w as f32);
                let paper = 225.0 + 20.0 * (y as f32 / h as f32);
                let on_paper = (135..350).contains(&x) && (48..354).contains(&y);
                scene.set(x, y, if on_paper { paper } else { desk } as u8);
            }
        }
        // Prima riga in grassetto 24 px sotto il bordo, poi testo normale.
        for (y0, th, x1) in [(72, 5, 340), (90, 4, 320), (100, 4, 310)] {
            for y in y0..y0 + th {
                for x in 150..x1 {
                    scene.set(x, y, 60);
                }
            }
        }
        for line in 0..20 {
            for y in 120 + line * 11..123 + line * 11 {
                for x in 150..300 + (line * 17) % 40 {
                    scene.set(x, y, 50);
                }
            }
        }
        let det = detect_page(&scene, &DetectConfig::default()).expect("foglio non rilevato");
        let top = (det.quad.tl.y + det.quad.tr.y) / 2.0;
        assert!((top - 48.0).abs() < 4.0, "lato alto a y={top}, atteso 48 ({:?})", det.quad.corners());
    }

    #[test]
    fn detects_synthetic_page() {
        let (scene, truth) = synthetic_scene();
        let cfg = DetectConfig::default();
        let det = detect_page(&scene, &cfg).expect("foglio non rilevato");
        eprintln!("truth  {:?}", truth.corners());
        eprintln!("detect {:?} ({:?} conf {:.3})", det.quad.corners(), det.method, det.confidence);
        let mut worst = 0.0f32;
        for (a, b) in det.quad.corners().iter().zip(truth.corners().iter()) {
            worst = worst.max(a.dist(*b));
        }
        assert!(
            worst < 30.0,
            "errore massimo {worst} px, metodo {:?}, conf {}",
            det.method,
            det.confidence
        );
    }
}

#[cfg(test)]
mod background_tests {
    use super::*;
    use scannio_core::image::{warp_gray, Fill};

    /// Piano con gradiente e rumore; sopra, un foglio prospettico con testo.
    #[test]
    fn background_subtraction_finds_page() {
        let (w, h) = (900usize, 700usize);
        let mut bg = Gray::new(w, h, 0);
        for y in 0..h {
            for x in 0..w {
                let v = 90.0 + 60.0 * (x as f32 / w as f32) + 8.0 * ((y as f32) / 40.0).sin();
                bg.set(x, y, v as u8);
            }
        }
        let truth = Quad::new(
            P::new(170.0, 90.0),
            P::new(760.0, 130.0),
            P::new(740.0, 610.0),
            P::new(150.0, 570.0),
        );
        let mut page = Gray::new(600, 800, 240);
        for line in 0..28 {
            let y = 60 + line * 26;
            for yy in y..y + 9 {
                for x in 50..520 {
                    page.set(x, yy, 30);
                }
            }
        }
        let hmat = scannio_core::geom::H::from_quad_to_quad(
            &[
                P::new(0.0, 0.0),
                P::new(600.0, 0.0),
                P::new(600.0, 800.0),
                P::new(0.0, 800.0),
            ],
            &truth.corners(),
        )
        .unwrap();
        let frame = warp_gray(&page, &hmat, w, h, Fill::Repeat);
        // Fuori dal foglio resta lo sfondo originale.
        let mut composited = bg.clone();
        for y in 0..h {
            for x in 0..w {
                if point_in_poly(&truth.poly(), P::new(x as f32, y as f32)) {
                    composited.set(x, y, frame.get(x, y));
                }
            }
        }

        let det = detect_with_background(&composited, &bg).expect("foglio non rilevato");
        let mut worst = 0.0f32;
        for (a, b) in det.quad.corners().iter().zip(truth.corners().iter()) {
            worst = worst.max(a.dist(*b));
        }
        assert!(worst < 25.0, "errore massimo {worst} px");
        assert!(det.confidence > 0.7);
    }
}
