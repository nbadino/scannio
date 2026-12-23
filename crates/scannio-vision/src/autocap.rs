//! Scatto automatico per la digitalizzazione veloce: l'utente gira le pagine
//! (o impila i fogli) e la camera scatta **una** volta per contenuto nuovo,
//! mai due volte sullo stesso, mai mentre una mano si muove.
//!
//! Il motore è una macchina a stati pura: riceve per ogni fotogramma
//! l'anteprima in luminanza (`Camera::grab_preview(520)`), il tempo del
//! fotogramma in millisecondi e il rilevamento (`detect_spread` per i libri,
//! `detect_page` per i fogli). Non legge l'orologio: una sequenza registrata
//! (`scannio record`) si riproduce identica nei test.
//!
//! Segnali:
//! - **movimento** su una griglia 80x60: frazione di pixel che cambiano più
//!   di 12 livelli rispetto al fotogramma precedente, dopo aver riportato la
//!   media globale a quella del precedente (sfarfallio della lampada ed
//!   esposizione automatica non contano). Misurato dentro e fuori dal quad;
//! - **assestamento**: nessun movimento e vertici fermi entro l'1% della
//!   diagonale per `settle_ms`;
//! - **contenuto**: firma = miniatura rettificata del quad, filtrata passa
//!   banda, confrontata con la firma dell'ultimo scatto per correlazione
//!   normalizzata (NCC > 0,92 = stesso contenuto). Nei libri le due metà si
//!   confrontano separatamente e devono cambiare **entrambe**: una mano
//!   appoggiata su una pagina non è una pagina nuova;
//! - **mano**: movimento che persiste solo dentro il quad blocca lo scatto
//!   finché la mano non esce (movimento fuori dal quad) o finché la scena non
//!   resta ferma a lungo; il chiamante controlla poi la pelle sul frame a
//!   piena risoluzione con [`skin_fraction`] e, se c'è, chiama
//!   [`AutoCapture::reject_hand`].
//!
//! Lo scatto avviene al **cambio di contenuto**, non alla rimozione del
//! foglio: girare una pagina basta, senza togliere nulla dal piano.

use std::collections::VecDeque;
use std::path::Path;

use scannio_core::geom::{Quad, H, P};
use scannio_core::image::{bilinear_rgb_f, box_blur, remap_gray, resize_area, Gray, Rgb};

use crate::book::is_skin;
use crate::detect::{point_in_poly, Detection};

/// Griglia su cui si misura il movimento.
const GRID_W: usize = 80;
const GRID_H: usize = 60;
/// Differenza di luminanza (0..255) oltre la quale un pixel "si muove".
const DIFF: f32 = 12.0;
/// Movimento solo dentro il quad per almeno questo tempo = mano sulla pagina.
const HAND_MS: u64 = 1200;
/// Firma: miniatura del foglio, o di ciascuna metà dello spread.
const SIG_SHEET: (usize, usize) = (128, 160);
const SIG_HALF: (usize, usize) = (96, 128);
/// Bordo escluso dal confronto (sfocatura passa banda + traslazioni).
const SIG_BORDER: usize = 12;
/// Traslazione massima (pixel di firma) cercata nel confronto: assorbe il
/// tremolio del rilevatore.
const SIG_SHIFT: i32 = 3;
/// Varianza sotto la quale una firma è "vuota" (pagina bianca).
const SIG_FLAT: f32 = 2.0;
/// Lato (circa) delle tessere confrontate una per una.
const TILE: usize = 32;
/// Scatti recenti con cui si confronta: rifotografare una pagina già presa
/// (mano che entra ed esce, libro riappoggiato) non scatta.
const HISTORY: usize = 3;
/// Prefiltro dell'anteprima prima di rettificare: senza, il campionamento
/// ridotto crea aliasing sulle righe di testo e mezzo pixel di tremolio del
/// quad fa sembrare diversa la stessa pagina (NCC 0,76 invece di 0,97).
const PRE_BLUR: usize = 2;
/// Passa banda della firma: box fine meno box largo (toglie luce e margini).
const FINE: usize = 2;
const COARSE: usize = 10;

/// Parametri del motore.
#[derive(Clone, Debug)]
pub struct AutoConfig {
    /// Tempo di quiete prima dello scatto (ms): è l'impostazione "velocità".
    /// 100 ms = due fotogrammi uguali di fila a 8 fps: su un libro girato a
    /// ritmo normale la mano lascia la pagina ferma solo 110-250 ms (con 350
    /// ms si perdevano 9 spread su 17).
    pub settle_ms: u64,
    /// Libro aperto: firma per metà, scatto solo se cambiano entrambe.
    pub book: bool,
    /// Frazione di pixel in movimento oltre la quale la scena non è ferma.
    pub motion_frac: f32,
    /// NCC sopra la quale il contenuto è lo stesso dell'ultimo scatto.
    pub same_ncc: f32,
    /// Spostamento massimo dei vertici durante l'assestamento, in frazione
    /// della diagonale dell'anteprima.
    pub corner_tol: f32,
}

impl Default for AutoConfig {
    fn default() -> Self {
        Self {
            settle_ms: 100,
            book: false,
            motion_frac: 0.004,
            same_ncc: 0.92,
            corner_tol: 0.01,
        }
    }
}

/// Stato mostrato all'utente.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AutoState {
    /// Nessun foglio sul piano.
    Empty,
    /// Qualcosa si muove.
    Moving,
    /// Scena ferma, in attesa: `progress` va da 0 a 1.
    Settling { progress: f32 },
    /// Contenuto già acquisito: si aspetta la prossima pagina.
    Captured,
    /// Una mano è sulla pagina: niente scatto finché non esce.
    HandOnPage,
}

/// Esito di un fotogramma.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub state: AutoState,
    /// `true` = scatta ora (leggere il frame a piena risoluzione).
    pub fire: bool,
    /// Frazione di pixel in movimento dentro e fuori dal quad (diagnostica).
    pub motion_in: f32,
    pub motion_out: f32,
}

/// Motore di scatto automatico. Un'istanza per sessione di scansione.
pub struct AutoCapture {
    pub cfg: AutoConfig,
    prev: Option<Gray>,
    /// Quad di riferimento dell'assestamento e da quando la scena è ferma.
    anchor: Option<Quad>,
    calm_since: Option<u64>,
    /// L'ultimo quad era lontano dal riferimento (ancora tollerato).
    outlier: bool,
    /// C'è stato movimento dall'ultima valutazione del contenuto.
    armed: bool,
    /// Inizio del movimento solo-dentro-il-quad in corso.
    in_only_since: Option<u64>,
    hand_hold: bool,
    /// Scatto scartato dal chiamante per una mano: si attende un movimento.
    rejected: bool,
    /// Firme degli ultimi scatti, la più recente in fondo.
    history: VecDeque<Signature>,
}

impl AutoCapture {
    pub fn new(cfg: AutoConfig) -> Self {
        Self {
            cfg,
            prev: None,
            anchor: None,
            calm_since: None,
            outlier: false,
            armed: true,
            in_only_since: None,
            hand_hold: false,
            rejected: false,
            history: VecDeque::new(),
        }
    }

    /// Elabora un fotogramma. `t_ms` è il tempo del fotogramma (monotono),
    /// `det` il rilevamento sull'anteprima (già filtrato per confidenza),
    /// con le coordinate di `preview`.
    pub fn update(&mut self, t_ms: u64, preview: &Gray, det: Option<&Detection>) -> Step {
        let small = resize_area(preview, GRID_W, GRID_H);
        let (sx, sy) = (GRID_W as f32 / preview.w as f32, GRID_H as f32 / preview.h as f32);
        let grid_quad = det.map(|d| {
            let s = |p: P| P::new(p.x * sx, p.y * sy);
            Quad::new(s(d.quad.tl), s(d.quad.tr), s(d.quad.br), s(d.quad.bl))
        });
        let (motion_in, motion_out) = self
            .prev
            .as_ref()
            .map_or((0.0, 0.0), |p| motion(p, &small, grid_quad.as_ref()));
        self.prev = Some(small);
        let mut step = Step {
            state: AutoState::Empty,
            fire: false,
            motion_in,
            motion_out,
        };

        let f = self.cfg.motion_frac;
        if motion_in > f || motion_out > f {
            self.armed = true;
            self.rejected = false;
            self.anchor = None;
            self.calm_since = None;
            if motion_out > f {
                // Movimento anche fuori: la mano entra o esce dal piano.
                self.in_only_since = None;
                self.hand_hold = false;
            } else if t_ms - *self.in_only_since.get_or_insert(t_ms) >= HAND_MS {
                self.hand_hold = true;
            }
            step.state = if self.hand_hold {
                AutoState::HandOnPage
            } else {
                AutoState::Moving
            };
            return step;
        }

        let Some(d) = det else {
            self.anchor = None;
            self.calm_since = None;
            return step;
        };
        let tol = self.cfg.corner_tol * (preview.w as f32).hypot(preview.h as f32);
        let steady = self.anchor.is_some_and(|a| corner_shift(&a, &d.quad) <= tol);
        if steady {
            self.outlier = false;
        } else if self.anchor.is_some() && !self.outlier {
            // Un solo fotogramma fuori posto (un pollice sull'angolo sposta
            // un vertice di ~20 px): si ignora, la scena è comunque ferma.
            self.outlier = true;
        } else {
            self.anchor = Some(d.quad);
            self.calm_since = Some(t_ms);
            self.outlier = false;
        }
        let quad = self.anchor.unwrap_or(d.quad);
        let calm = t_ms - self.calm_since.unwrap_or(t_ms);
        let settle = self.cfg.settle_ms;
        if calm >= settle {
            self.in_only_since = None;
        }
        // Una mano immobile per settle + 150 ms sblocca il confronto (la carta
        // che si assesta dopo la pagina girata muove solo "dentro" e non deve
        // rallentare lo scatto); la pelle la ferma il chiamante.
        if self.rejected || (self.hand_hold && calm < settle + 150) {
            step.state = AutoState::HandOnPage;
            return step;
        }
        if !self.armed {
            step.state = AutoState::Captured;
            return step;
        }
        if calm < settle {
            step.state = AutoState::Settling {
                progress: calm as f32 / settle as f32,
            };
            return step;
        }

        // Scena ferma: si valuta il contenuto una sola volta per quiete.
        self.armed = false;
        self.hand_hold = false;
        step.state = AutoState::Captured;
        let Some(sig) = Signature::new(preview, &quad, self.cfg.book) else {
            return step;
        };
        if self.history.iter().all(|old| sig.differs(old, self.cfg.same_ncc)) {
            if self.history.len() == HISTORY {
                self.history.pop_front();
            }
            self.history.push_back(sig);
            step.fire = true;
        }
        step
    }

    /// Il chiamante ha scartato lo scatto appena dato (pelle sulla pagina):
    /// si torna alla firma precedente e si attende che la mano si muova.
    pub fn reject_hand(&mut self) {
        self.history.pop_back();
        self.rejected = true;
        self.armed = false;
    }
}

/// Frazione di pixel in movimento (dentro, fuori dal quad) fra due griglie.
fn motion(a: &Gray, b: &Gray, quad: Option<&Quad>) -> (f32, f32) {
    let mean = |g: &Gray| g.data.iter().map(|&v| v as f32).sum::<f32>() / g.data.len() as f32;
    // Guadagno globale: lampada che sfarfalla ed esposizione automatica
    // scalano tutta l'immagine, non sono movimento.
    let k = mean(a) / mean(b).max(1.0);
    let poly = quad.map(|q| q.poly());
    let (mut n_in, mut m_in, mut n_out, mut m_out) = (0u32, 0u32, 0u32, 0u32);
    for y in 0..a.h {
        for x in 0..a.w {
            let i = y * a.w + x;
            let moved = (a.data[i] as f32 - b.data[i] as f32 * k).abs() > DIFF;
            let inside = poly
                .as_ref()
                .is_some_and(|p| point_in_poly(p, P::new(x as f32 + 0.5, y as f32 + 0.5)));
            if inside {
                n_in += 1;
                m_in += moved as u32;
            } else {
                n_out += 1;
                m_out += moved as u32;
            }
        }
    }
    let frac = |m: u32, n: u32| if n == 0 { 0.0 } else { m as f32 / n as f32 };
    (frac(m_in, n_in), frac(m_out, n_out))
}

fn corner_shift(a: &Quad, b: &Quad) -> f32 {
    a.corners()
        .iter()
        .zip(b.corners().iter())
        .map(|(p, q)| p.dist(*q))
        .fold(0.0, f32::max)
}

/// Firma del contenuto: una o due miniature rettificate e filtrate passa
/// banda (senza illuminazione né impaginazione, resta la "trama" del testo).
struct Signature {
    parts: Vec<Vec<f32>>,
    w: usize,
    h: usize,
}

impl Signature {
    fn new(preview: &Gray, quad: &Quad, book: bool) -> Option<Self> {
        let (pw, ph) = if book { SIG_HALF } else { SIG_SHEET };
        let w = if book { 2 * pw } else { pw };
        let hm = H::from_rect_to_quad(w as f32, ph as f32, quad)?;
        let src = box_blur(preview, PRE_BLUR);
        let rect = remap_gray(&src, w, ph, 0, |x, y| {
            let p = hm.apply(P::new(x, y));
            (p.x, p.y)
        });
        let halves: Vec<Gray> = if book {
            vec![rect.crop(0, 0, pw as i32, ph as i32), rect.crop(pw as i32, 0, pw as i32, ph as i32)]
        } else {
            vec![rect]
        };
        let parts = halves
            .iter()
            .map(|g| {
                let (fine, coarse) = (box_blur(g, FINE), box_blur(g, COARSE));
                fine.data
                    .iter()
                    .zip(&coarse.data)
                    .map(|(&a, &b)| a as f32 - b as f32)
                    .collect()
            })
            .collect();
        Some(Self { parts, w: pw, h: ph })
    }

    /// `true` se tutte le parti con contenuto sono cambiate (almeno una parte
    /// deve avere testo cambiato; una pagina bianca su entrambi gli spread è
    /// neutra e non blocca lo scatto se l'altra pagina è nuova).
    fn differs(&self, old: &Signature, same_ncc: f32) -> bool {
        if self.parts.len() != old.parts.len() {
            return false;
        }
        let mut any_counted = false;
        for (a, b) in self.parts.iter().zip(&old.parts) {
            let (counted, changed) = part_change_counts(a, b, self.w, self.h, same_ncc);
            if counted > 0 {
                any_counted = true;
                if (changed as f32) < 0.6 * counted as f32 {
                    return false;
                }
            }
        }
        any_counted
    }
}

/// Conta `(tessere_con_testo, tessere_cambiate)` tra due parti.
/// Ogni tessera si allinea da sola (±3 px): la curvatura della pagina che
/// si appiattisce non conta. Una mano copre poche tessere: non basta.
fn part_change_counts(a: &[f32], b: &[f32], w: usize, h: usize, same_ncc: f32) -> (u32, u32) {
    let bd = SIG_BORDER;
    let (nx, ny) = ((w - 2 * bd) / TILE, (h - 2 * bd) / TILE);
    let (tw, th) = ((w - 2 * bd) / nx, (h - 2 * bd) / ny);
    let (mut counted, mut changed) = (0u32, 0u32);
    for j in 0..ny {
        for i in 0..nx {
            let (x0, y0) = (bd + i * tw, bd + j * th);
            if let Some(r) = ncc_shift(a, b, w, (x0, y0, x0 + tw, y0 + th)) {
                counted += 1;
                changed += (r <= same_ncc) as u32;
            }
        }
    }
    (counted, changed)
}

/// NCC massima su piccole traslazioni di `b` rispetto ad `a`, nella tessera
/// `(x0, y0, x1, y1)`. `None` se è bianca in entrambe.
fn ncc_shift(a: &[f32], b: &[f32], w: usize, (x0, y0, x1, y1): (usize, usize, usize, usize)) -> Option<f32> {
    let mut best = f32::MIN;
    for dy in -SIG_SHIFT..=SIG_SHIFT {
        for dx in -SIG_SHIFT..=SIG_SHIFT {
            let (mut sa, mut sb, mut saa, mut sbb, mut sab) = (0f64, 0f64, 0f64, 0f64, 0f64);
            for y in y0..y1 {
                let yb = (y as i32 + dy) as usize;
                for x in x0..x1 {
                    let va = a[y * w + x] as f64;
                    let vb = b[yb * w + (x as i32 + dx) as usize] as f64;
                    sa += va;
                    sb += vb;
                    saa += va * va;
                    sbb += vb * vb;
                    sab += va * vb;
                }
            }
            let n = ((x1 - x0) * (y1 - y0)) as f64;
            let (ma, mb) = (sa / n, sb / n);
            let (va, vb) = (saa / n - ma * ma, sbb / n - mb * mb);
            let flat = SIG_FLAT as f64;
            let r = match (va < flat, vb < flat) {
                (true, true) => return None,
                (true, false) | (false, true) => 0.0,
                _ => ((sab / n - ma * mb) / (va * vb).sqrt()) as f32,
            };
            best = best.max(r);
        }
    }
    Some(best)
}

/// Frazione di pelle nell'area del testo (76% centrale di ogni pagina) del
/// frame a piena risoluzione; `quad` in coordinate di `frame`. Sopra ~0,005
/// c'è una mano sulla pagina: scartare lo scatto e attendere.
///
/// Nei libri il render sbianca già le dita sui margini esterni, quindi i
/// margini qui non contano. La carta ingiallita cade spesso nell'intervallo
/// "pelle": contano solo i pixel che si staccano dal colore mediano della
/// pagina.
pub fn skin_fraction(frame: &Rgb, quad: &Quad, book: bool) -> f32 {
    let Some(hm) = H::from_rect_to_quad(1.0, 1.0, quad) else {
        return 0.0;
    };
    let pages: &[(f32, f32)] = if book {
        // Esclude i margini esterni (fino al 9% dello spread = 18% della pagina)
        // dove poggiano i pollici che tengono aperto il libro e vengono già
        // rimossi automaticamente da `book::finger_mask`.
        &[(0.09, 0.45), (0.55, 0.91)]
    } else {
        &[(0.12, 0.88)]
    };
    const N: usize = 64;
    let mut px = Vec::with_capacity(N * N * pages.len());
    for &(u0, u1) in pages {
        for j in 0..N {
            for i in 0..N {
                let u = u0 + (u1 - u0) * (i as f32 + 0.5) / N as f32;
                let v = 0.12 + 0.76 * (j as f32 + 0.5) / N as f32;
                let p = hm.apply(P::new(u, v));
                if let Some(c) = bilinear_rgb_f(frame, p.x - 0.5, p.y - 0.5) {
                    px.push(c);
                }
            }
        }
    }
    if px.is_empty() {
        return 0.0;
    }
    let mut paper = [0f32; 3];
    for (c, out) in paper.iter_mut().enumerate() {
        let mut ch: Vec<f32> = px.iter().map(|p| p[c]).collect();
        ch.sort_by(|a, b| a.partial_cmp(b).unwrap());
        *out = ch[ch.len() / 2];
    }
    let far = |c: &[f32; 3]| (0..3).map(|k| (c[k] - paper[k]).powi(2)).sum::<f32>() > 40.0 * 40.0;
    px.iter().filter(|c| is_skin(**c) && far(c)).count() as f32 / px.len() as f32
}

/// Tentativi massimi su un frame sfocato prima di accettarlo comunque.
pub const SHARP_RETRIES: u32 = 2;

/// Controllo di nitidezza degli scatti a piena risoluzione: confronta la
/// varianza del laplaciano (`laplacian_variance`) con la mediana recente.
#[derive(Clone, Debug, Default)]
pub struct SharpnessGate {
    recent: VecDeque<f32>,
}

impl SharpnessGate {
    /// `true` se `lap_var` è sotto il 60% della mediana degli ultimi scatti
    /// (servono almeno 3 valori per giudicare): riprovare con un altro frame.
    pub fn is_blurry(&self, lap_var: f32) -> bool {
        if self.recent.len() < 3 {
            return false;
        }
        let mut v: Vec<f32> = self.recent.iter().copied().collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        lap_var < 0.6 * v[v.len() / 2]
    }

    /// Registra la nitidezza di uno scatto accettato.
    pub fn record(&mut self, lap_var: f32) {
        self.recent.push_back(lap_var);
        if self.recent.len() > 9 {
            self.recent.pop_front();
        }
    }
}

/// Lato del foglio in fronte/retro.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Face {
    Front,
    Back,
}

/// Esito di uno scatto in fronte/retro.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DuplexShot {
    pub face: Face,
    /// Il retro non ha le misure del fronte (oltre il 4%): forse è stato
    /// saltato un foglio o girato quello sbagliato.
    pub size_mismatch: bool,
}

/// Fogli fronte/retro: alterna Fronte e Retro a ogni scatto.
#[derive(Clone, Debug, Default)]
pub struct Duplex {
    front: Option<(f32, f32)>,
}

impl Duplex {
    /// Registra uno scatto col quad del foglio (qualunque sistema di
    /// coordinate, purché sempre lo stesso).
    pub fn shot(&mut self, quad: &Quad) -> DuplexShot {
        let (w, h) = quad.size_estimate();
        let size = (w.min(h), w.max(h));
        match self.front.take() {
            None => {
                self.front = Some(size);
                DuplexShot { face: Face::Front, size_mismatch: false }
            }
            Some(f) => DuplexShot {
                face: Face::Back,
                size_mismatch: (size.0 - f.0).abs() > 0.04 * f.0 || (size.1 - f.1).abs() > 0.04 * f.1,
            },
        }
    }
}

/// Salva un'anteprima in PGM binario (formato di `scannio record`).
pub fn save_pgm(path: &Path, g: &Gray) -> std::io::Result<()> {
    let mut buf = format!("P5\n{} {}\n255\n", g.w, g.h).into_bytes();
    buf.extend_from_slice(&g.data);
    std::fs::write(path, buf)
}

/// Legge un PGM binario scritto da [`save_pgm`].
pub fn load_pgm(path: &Path) -> std::io::Result<Gray> {
    let bytes = std::fs::read(path)?;
    let bad = || std::io::Error::new(std::io::ErrorKind::InvalidData, "PGM non valido");
    // Intestazione: 4 campi separati da spazi, poi un solo spazio e i dati.
    let mut fields = Vec::new();
    let mut i = 0;
    while fields.len() < 4 {
        while bytes.get(i).ok_or_else(bad)?.is_ascii_whitespace() {
            i += 1;
        }
        let s = i;
        while !bytes.get(i).ok_or_else(bad)?.is_ascii_whitespace() {
            i += 1;
        }
        fields.push(std::str::from_utf8(&bytes[s..i]).map_err(|_| bad())?.to_string());
    }
    let (w, h): (usize, usize) = (fields[1].parse().map_err(|_| bad())?, fields[2].parse().map_err(|_| bad())?);
    let data = bytes.get(i + 1..i + 1 + w * h).ok_or_else(bad)?;
    if fields[0] != "P5" {
        return Err(bad());
    }
    Ok(Gray::from_vec(w, h, data.to_vec()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detect::Method;

    const W: usize = 520;
    const H_: usize = 390;
    /// La camera a piena risoluzione dà ~8 fotogrammi al secondo.
    const DT: u64 = 125;

    #[derive(Clone, Copy)]
    struct Sheet {
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        seed: u32,
    }

    impl Sheet {
        fn quad(&self) -> Quad {
            Quad::new(
                P::new(self.x, self.y),
                P::new(self.x + self.w, self.y),
                P::new(self.x + self.w, self.y + self.h),
                P::new(self.x, self.y + self.h),
            )
        }
    }

    fn mix(mut x: u32) -> u32 {
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb_352d);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846c_a68b);
        x ^ (x >> 16)
    }

    /// Testo sintetico: righe di "parole" con la stessa griglia di righe per
    /// ogni pagina (caso peggiore: pagine consecutive dello stesso libro).
    fn ink(seed: u32, u: usize, v: usize, pw: usize, ph: usize) -> bool {
        const M: usize = 14;
        if u < M || v < M || u + M >= pw || v + M >= ph {
            return false;
        }
        let (line, row) = (((v - M) / 8) as u32, (v - M) % 8);
        let (word, col) = (((u - M) / 11) as u32, (u - M) % 11);
        let hsh = |a: u32, b: u32| mix(mix(seed.wrapping_add(0x9E37_79B9)) ^ mix(a).wrapping_add(b.wrapping_mul(0x85EB_CA6B)));
        let len = 6 + hsh(line, 9999) % 12;
        row < 4 && col < 8 && hsh(line, 7777) % 9 != 0 && word < len && hsh(line, word) % 6 != 0
    }

    fn render(sheets: &[Sheet], hand: Option<(f32, f32)>, gain: f32) -> Gray {
        let mut g = Gray::new(W, H_, 50);
        for s in sheets {
            for y in 0..H_ {
                for x in 0..W {
                    let (u, v) = (x as f32 - s.x, y as f32 - s.y);
                    if u >= 0.0 && v >= 0.0 && u < s.w && v < s.h {
                        let i = ink(s.seed, u as usize, v as usize, s.w as usize, s.h as usize);
                        g.set(x, y, if i { 70 } else { 225 });
                    }
                }
            }
        }
        if let Some((cx, cy)) = hand {
            for y in 0..H_ {
                for x in 0..W {
                    let (dx, dy) = ((x as f32 - cx) / 45.0, (y as f32 - cy) / 30.0);
                    if dx * dx + dy * dy <= 1.0 {
                        g.set(x, y, 150);
                    }
                }
            }
        }
        for v in g.data.iter_mut() {
            *v = (*v as f32 * gain).min(255.0) as u8;
        }
        g
    }

    /// Spread di due pagine affiancate e il suo quad.
    fn spread(seed: u32) -> [Sheet; 2] {
        let p = |x, seed| Sheet { x, y: 35.0, w: 220.0, h: 320.0, seed };
        [p(40.0, seed), p(260.0, seed + 1)]
    }

    fn spread_quad() -> Quad {
        Quad::new(P::new(40.0, 35.0), P::new(480.0, 35.0), P::new(480.0, 355.0), P::new(40.0, 355.0))
    }

    /// Rumore del rilevatore: ±1,5 px sui vertici.
    fn jitter(q: &Quad, i: usize) -> Quad {
        let j = |p: P, k: u32| {
            let r = mix(i as u32 * 4 + k);
            P::new(p.x + (r % 4) as f32 - 1.5, p.y + ((r >> 8) % 4) as f32 - 1.5)
        };
        Quad::new(j(q.tl, 0), j(q.tr, 1), j(q.br, 2), j(q.bl, 3))
    }

    type Frame = (Gray, Option<Quad>);

    /// Indici dei fotogrammi che hanno scattato e stati attraversati.
    fn run(eng: &mut AutoCapture, frames: &[Frame]) -> (Vec<usize>, Vec<AutoState>) {
        let mut shots = Vec::new();
        let mut states = Vec::new();
        for (i, (g, q)) in frames.iter().enumerate() {
            let det = q.map(|q| Detection {
                quad: jitter(&q, i),
                confidence: 0.9,
                method: Method::Paper,
            });
            let s = eng.update(i as u64 * DT, g, det.as_ref());
            if s.fire {
                shots.push(i);
            }
            states.push(s.state);
        }
        (shots, states)
    }

    fn still(frames: &mut Vec<Frame>, sheets: &[Sheet], q: Option<Quad>, n: usize) {
        let g = render(sheets, None, 1.0);
        frames.extend((0..n).map(|_| (g.clone(), q)));
    }

    /// Mano che attraversa il piano da destra a sinistra; `swap` cambia il
    /// contenuto a metà passaggio (pagina girata).
    fn sweep(frames: &mut Vec<Frame>, before: &[Sheet], after: &[Sheet], q: Option<Quad>) {
        for k in 0..8 {
            let sheets = if k < 4 { before } else { after };
            let x = 580.0 - 85.0 * k as f32;
            frames.push((render(sheets, Some((x, 200.0)), 1.0), q));
        }
    }

    #[test]
    fn sheet_then_stacked_sheet() {
        let mut eng = AutoCapture::new(AutoConfig::default());
        let mut f = Vec::new();
        still(&mut f, &[], None, 4);
        let a = Sheet { x: 150.0, y: 30.0, w: 210.0, h: 300.0, seed: 1 };
        for k in 0..5 {
            let s = Sheet { x: -200.0 + 70.0 * k as f32, ..a };
            f.push((render(&[s], None, 1.0), (s.x >= 0.0).then(|| s.quad())));
        }
        still(&mut f, &[a], Some(a.quad()), 8);
        // Una mano passa sopra senza cambiare nulla: nessun doppio scatto.
        sweep(&mut f, &[a], &[a], Some(a.quad()));
        still(&mut f, &[a], Some(a.quad()), 8);
        // Secondo foglio appoggiato sopra, poco spostato.
        let b = Sheet { x: 160.0, y: 40.0, seed: 2, ..a };
        for k in 0..5 {
            let s = Sheet { x: -190.0 + 70.0 * k as f32, ..b };
            let q = if s.x >= 0.0 { s.quad() } else { a.quad() };
            f.push((render(&[a, s], None, 1.0), Some(q)));
        }
        still(&mut f, &[a, b], Some(b.quad()), 8);
        let (shots, _) = run(&mut eng, &f);
        assert_eq!(shots.len(), 2, "scatti {shots:?}");
        assert!(shots[0] >= 9 && shots[1] >= 40, "scatti {shots:?}");
    }

    #[test]
    fn book_page_turns() {
        let mut eng = AutoCapture::new(AutoConfig { book: true, ..Default::default() });
        let q = Some(spread_quad());
        let mut f = Vec::new();
        still(&mut f, &spread(1), q, 8);
        for turn in 0..3 {
            let (before, after) = (spread(1 + 10 * turn), spread(11 + 10 * turn));
            sweep(&mut f, &before, &after, q);
            still(&mut f, &after, q, 8);
        }
        let (shots, _) = run(&mut eng, &f);
        assert_eq!(shots.len(), 4, "scatti {shots:?}");
    }

    #[test]
    fn hand_resting_on_one_page() {
        let mut eng = AutoCapture::new(AutoConfig { book: true, ..Default::default() });
        let q = Some(spread_quad());
        let s = spread(1);
        let mut f = Vec::new();
        still(&mut f, &s, q, 8);
        // Entra dal basso, trema sulla pagina sinistra, si ferma, esce.
        for k in 0..4 {
            f.push((render(&s, Some((150.0, 440.0 - 60.0 * k as f32)), 1.0), q));
        }
        for k in 0..10 {
            let d = if k % 2 == 0 { 3.0 } else { -3.0 };
            f.push((render(&s, Some((150.0 + d, 200.0)), 1.0), q));
        }
        let rest = render(&s, Some((150.0, 200.0)), 1.0);
        f.extend((0..16).map(|_| (rest.clone(), q)));
        for k in 0..4 {
            f.push((render(&s, Some((150.0, 260.0 + 60.0 * k as f32)), 1.0), q));
        }
        still(&mut f, &s, q, 8);
        let (shots, states) = run(&mut eng, &f);
        assert_eq!(shots.len(), 1, "scatti {shots:?}");
        assert!(states.contains(&AutoState::HandOnPage), "{states:?}");
    }

    /// Come nella sessione reale: libro in modo Fogli (una sola parte), la
    /// mano che lo tiene entra sulla pagina, si ferma, esce. Uno scatto solo.
    #[test]
    fn hand_on_single_part_is_not_a_new_page() {
        let mut eng = AutoCapture::new(AutoConfig::default());
        let q = Some(spread_quad());
        let s = spread(1);
        let mut f = Vec::new();
        still(&mut f, &s, q, 6);
        for k in 0..3 {
            f.push((render(&s, Some((90.0, 440.0 - 50.0 * k as f32)), 1.0), q));
        }
        let rest = render(&s, Some((90.0, 320.0)), 1.0);
        f.extend((0..8).map(|_| (rest.clone(), q)));
        for k in 0..3 {
            f.push((render(&s, Some((90.0, 360.0 + 50.0 * k as f32)), 1.0), q));
        }
        still(&mut f, &s, q, 8);
        let (shots, _) = run(&mut eng, &f);
        assert_eq!(shots.len(), 1, "scatti {shots:?}");
    }

    #[test]
    fn lamp_flicker_is_not_motion() {
        let mut eng = AutoCapture::new(AutoConfig::default());
        let a = Sheet { x: 150.0, y: 30.0, w: 210.0, h: 300.0, seed: 3 };
        let gains = [1.0, 0.86, 1.1, 0.93, 1.05];
        let f: Vec<Frame> = (0..32)
            .map(|i| (render(&[a], None, gains[i % gains.len()]), Some(a.quad())))
            .collect();
        let (shots, _) = run(&mut eng, &f);
        assert_eq!(shots.len(), 1, "scatti {shots:?}");
    }

    #[test]
    fn slow_settle_fires_once_when_still() {
        let mut eng = AutoCapture::new(AutoConfig::default());
        let mut x = 40.0f32;
        let mut xs = Vec::new();
        let mut f = Vec::new();
        for k in 0..30 {
            x += (12.0 * (1.0 - k as f32 / 20.0)).max(0.0);
            let s = Sheet { x: x.round(), y: 30.0, w: 210.0, h: 300.0, seed: 4 };
            xs.push(s.x);
            f.push((render(&[s], None, 1.0), Some(s.quad())));
        }
        let (shots, _) = run(&mut eng, &f);
        assert_eq!(shots.len(), 1, "scatti {shots:?}");
        let tol = 0.01 * (W as f32).hypot(H_ as f32);
        assert!(xs[29] - xs[shots[0]] <= tol, "scatto in movimento: {shots:?} {xs:?}");
    }

    #[test]
    fn rejected_shot_waits_for_the_hand() {
        let mut eng = AutoCapture::new(AutoConfig::default());
        let a = Sheet { x: 150.0, y: 30.0, w: 210.0, h: 300.0, seed: 5 };
        let mut f = Vec::new();
        still(&mut f, &[a], Some(a.quad()), 8);
        let (shots, _) = run(&mut eng, &f);
        assert_eq!(shots.len(), 1);
        eng.reject_hand();
        let g = render(&[a], None, 1.0);
        for i in 8..20 {
            let s = eng.update(i * DT, &g, Some(&Detection { quad: a.quad(), confidence: 0.9, method: Method::Paper }));
            assert!(!s.fire);
            assert_eq!(s.state, AutoState::HandOnPage);
        }
        // La mano si toglie: movimento, quiete, nuovo scatto.
        let mut f2 = Vec::new();
        sweep(&mut f2, &[a], &[a], Some(a.quad()));
        still(&mut f2, &[a], Some(a.quad()), 8);
        let mut fired = 0;
        for (i, (g, q)) in f2.iter().enumerate() {
            let det = q.map(|q| Detection { quad: q, confidence: 0.9, method: Method::Paper });
            fired += eng.update((20 + i as u64) * DT, g, det.as_ref()).fire as u32;
        }
        assert_eq!(fired, 1);
    }

    #[test]
    fn ncc_separates_pages() {
        let a = Sheet { x: 150.0, y: 30.0, w: 210.0, h: 300.0, seed: 6 };
        let g = render(&[a], None, 1.0);
        let s0 = Signature::new(&g, &a.quad(), false).unwrap();
        let s1 = Signature::new(&g, &jitter(&a.quad(), 3), false).unwrap();
        let b = Sheet { seed: 7, ..a };
        let s2 = Signature::new(&render(&[b], None, 0.9), &a.quad(), false).unwrap();
        assert!(!s1.differs(&s0, 0.92), "stessa pagina vista come diversa");
        assert!(s2.differs(&s0, 0.92), "pagina diversa vista come uguale");
    }

    #[test]
    fn skin_only_in_text_area() {
        let paper = [228u8, 214, 186]; // carta ingiallita: "pelle" per YCbCr
        let mut img = Rgb::new(400, 300, 40);
        for y in 20..280 {
            for x in 50..350 {
                img.set(x, y, paper);
            }
        }
        let q = Quad::new(P::new(50.0, 20.0), P::new(350.0, 20.0), P::new(350.0, 280.0), P::new(50.0, 280.0));
        assert!(skin_fraction(&img, &q, false) < 0.001);
        // Dito sul margine: ignorato.
        for y in 120..160 {
            for x in 50..64 {
                img.set(x, y, [200, 140, 110]);
            }
        }
        assert!(skin_fraction(&img, &q, true) < 0.001);
        // Mano al centro della pagina destra.
        for y in 100..180 {
            for x in 240..300 {
                img.set(x, y, [200, 140, 110]);
            }
        }
        assert!(skin_fraction(&img, &q, true) > 0.005);
    }

    #[test]
    fn sharpness_and_duplex() {
        let mut g = SharpnessGate::default();
        assert!(!g.is_blurry(1.0), "senza storia si accetta");
        for v in [100.0, 110.0, 95.0] {
            g.record(v);
        }
        assert!(g.is_blurry(50.0));
        assert!(!g.is_blurry(70.0));

        let mut d = Duplex::default();
        let q = |w: f32, h: f32| Quad::new(P::new(0.0, 0.0), P::new(w, 0.0), P::new(w, h), P::new(0.0, h));
        assert_eq!(d.shot(&q(210.0, 297.0)), DuplexShot { face: Face::Front, size_mismatch: false });
        // Retro ruotato di 90°: stesse misure.
        assert_eq!(d.shot(&q(297.0, 212.0)), DuplexShot { face: Face::Back, size_mismatch: false });
        assert_eq!(d.shot(&q(210.0, 297.0)).face, Face::Front);
        assert!(d.shot(&q(148.0, 210.0)).size_mismatch);
    }

    /// Riproduce le sequenze reali in `samples/sequences/<nome>/` (da
    /// `scannio record`). Con `expected.txt` verifica il numero di scatti.
    #[test]
    fn replay_recorded_sequences() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../samples/sequences");
        let Ok(dirs) = std::fs::read_dir(&root) else {
            eprintln!("nessuna sequenza in {}: test saltato", root.display());
            return;
        };
        for dir in dirs.flatten().map(|e| e.path()).filter(|p| p.is_dir()) {
            let book = dir.join("book").exists();
            let mut files: Vec<_> = std::fs::read_dir(&dir)
                .unwrap()
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|e| e == "pgm"))
                .collect();
            files.sort();
            let mut eng = AutoCapture::new(AutoConfig { book, ..Default::default() });
            // SCANNIO_SETTLE=ms: prova altre velocità sulla stessa sequenza.
            if let Some(ms) = std::env::var("SCANNIO_SETTLE").ok().and_then(|v| v.parse().ok()) {
                eng.cfg.settle_ms = ms;
            }
            let cfg = crate::DetectConfig::default();
            let mut shots = Vec::new();
            for p in &files {
                let t: u64 = p.file_stem().and_then(|s| s.to_str()).and_then(|s| s.parse().ok()).unwrap_or(0);
                let g = load_pgm(p).unwrap();
                let det = if book { crate::detect::detect_spread(&g, &cfg) } else { crate::detect_page(&g, &cfg) }
                    .filter(|d| d.confidence >= 0.2);
                let s = eng.update(t, &g, det.as_ref());
                // SCANNIO_TRACE=1: una riga per fotogramma, per tarare le soglie.
                if std::env::var_os("SCANNIO_TRACE").is_some() {
                    eprintln!(
                        "{t:>6} det={} in={:.3} out={:.3} {:?}{}",
                        det.is_some() as u8,
                        s.motion_in,
                        s.motion_out,
                        s.state,
                        if s.fire { " SCATTO" } else { "" }
                    );
                }
                if s.fire {
                    shots.push(t);
                }
            }
            eprintln!(
                "{}: {} fotogrammi, {} scatti (ms {:?})",
                dir.display(),
                files.len(),
                shots.len(),
                shots
            );
            if let Ok(s) = std::fs::read_to_string(dir.join("expected.txt")) {
                assert_eq!(shots.len(), s.trim().parse::<usize>().unwrap(), "{}", dir.display());
            }
        }
    }
}
