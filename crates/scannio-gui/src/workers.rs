//! Thread di lavoro: camera (anteprima e scatto), coda di elaborazione,
//! rielaborazione per l'editor e caricamento immagini. La UI possiede il
//! progetto: i thread le mandano risultati e lei li applica (nessun lock
//! sul modello, nessun lavoro pesante nel thread della UI).

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eframe::egui;
use scannio_core::geom::{Quad, H, P};
use scannio_core::image::{remap_gray, Gray, Rgb};
use scannio_vision::autocap::{skin_fraction, AutoCapture, AutoConfig, AutoState};
use scannio_vision::Detection;
use scannio_core::types::Effect;
use scannio_scan::project::{self, Page, Project, Word};
use scannio_scan::{ScanOptions, ScannedPage, Scanner};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Sheets,
    Book,
    Duplex,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Sheets => "sheets",
            Mode::Book => "book",
            Mode::Duplex => "duplex",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        [Mode::Sheets, Mode::Book, Mode::Duplex].into_iter().find(|m| m.as_str() == s)
    }
}

/// Nota di ripristino di uno scatto: "modo documento effetto".
pub fn job_note(mode: Mode, doc: u64, effect: Effect) -> String {
    format!("{} {doc} {}", mode.as_str(), effect.as_str())
}

pub fn parse_job_note(note: &str) -> Option<(Mode, u64, Effect)> {
    let mut it = note.split_whitespace();
    Some((Mode::parse(it.next()?)?, it.next()?.parse().ok()?, Effect::parse(it.next()?)?))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Speed {
    Slow,
    Normal,
    Fast,
}

impl Speed {
    /// Secondi di immobilità prima dello scatto automatico.
    pub fn hold(self) -> f32 {
        match self {
            // A 8 fps: 0,1 s = due fotogrammi uguali di fila. Su un libro
            // girato a ritmo normale la pagina resta ferma 110-250 ms.
            Speed::Slow => 0.4,
            Speed::Normal => 0.2,
            Speed::Fast => 0.1,
        }
    }
}

/// Indicazione per l'utente durante l'acquisizione.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Guide {
    /// Scatto automatico spento.
    Manual,
    NoPage,
    /// Movimento sul foglio (mano, pagina che gira).
    Moving,
    /// Mano ferma sulla pagina: niente scatto finché non si toglie.
    Hand,
    /// Fermo: avanzamento verso lo scatto (0..1).
    Holding(f32),
    Fired,
    /// Scattato: in attesa del cambio pagina.
    Turn,
}

/// Comandi per il thread della camera.
pub struct CamCtl {
    pub device: Option<String>,
    pub mode: Mode,
    pub auto: bool,
    /// Vista Scansione aperta: fuori da lì lo scatto automatico tace.
    pub active: bool,
    pub speed: Speed,
    pub lamp: bool,
    pub shoot: bool,
    pub restart: bool,
    pub shutdown: bool,
    /// Documento di destinazione degli scatti.
    pub doc: u64,
    /// Pagina da sostituire con il prossimo scatto.
    pub retake: Option<u64>,
    pub effect: Effect,
}

pub struct Shared {
    pub ctl: Mutex<CamCtl>,
    /// Scatti in coda o in elaborazione.
    pub pending: AtomicUsize,
    /// Rielaborazioni a piena risoluzione in corso.
    pub rendering: AtomicUsize,
    pub dir: PathBuf,
    pub dpi: f32,
}

pub struct Job {
    pub frame: Rgb,
    /// Originale già salvato in `raw/` (con la nota di ripristino); `None` =
    /// lo salva l'elaborazione.
    pub original: Option<String>,
    pub mode: Mode,
    pub doc: u64,
    pub replace: Option<u64>,
    pub effect: Effect,
}

pub struct RenderJob {
    pub page: Page,
    pub full: bool,
    pub seq: u64,
}

pub enum Load {
    /// Immagine del progetto (percorso relativo) ridotta a `max` px.
    Image { rel: String, max: u32 },
}

pub enum Msg {
    Live {
        image: Rgb,
        quad: Option<Quad>,
        spread: Option<scannio_vision::SpreadDetection>,
        gutter: Option<[P; 2]>,
        guide: Guide,
        fps: f32,
    },
    CamReady(String),
    /// Il thread camera è passato da solo al modo Libro.
    BookDetected,
    CamError(String),
    Captured { job_doc: u64, mode: Mode, replace: Option<u64>, original: String, pages: Vec<ScannedPage>, thumbs: Vec<Rgb>, effect: Effect },
    Dropped(String),
    Image { rel: String, max: u32, image: Rgb },
    Preview { page: u64, seq: u64, image: Rgb },
    Rendered { page: Page, rel: String, size: (usize, usize), thumb: Rgb, display: Rgb },
    /// Una pagina è uscita dall'OCR dell'esportazione: `page` è
    /// (id, immagine riconosciuta, parole, testo), se c'è del testo.
    ExportOcr { done: usize, total: usize, page: Option<(u64, String, Vec<Word>, String)> },
    /// OCR finito: si scrive il documento `.0` di `.1`.
    ExportWriting(usize, usize),
    Exported { results: Vec<Result<PathBuf, String>>, failed: usize },
    Ocr { page: u64, words: Vec<Word>, text: String },
    Error(String),
}

pub const THUMB: u32 = 360;
pub const DISPLAY: u32 = 1600;

/// Riduzione di qualità (filtro a scatola), per miniature leggibili.
pub fn shrink(img: &Rgb, max: u32) -> Rgb {
    if img.w.max(img.h) as u32 <= max {
        return img.clone();
    }
    let buf = image::RgbImage::from_raw(img.w as u32, img.h as u32, img.data.clone()).expect("dimensioni");
    let s = max as f32 / img.w.max(img.h) as f32;
    let t = image::imageops::thumbnail(&buf, ((img.w as f32 * s).round() as u32).max(1), ((img.h as f32 * s).round() as u32).max(1));
    Rgb::from_vec(t.width() as usize, t.height() as usize, t.into_raw())
}

// ---------------------------------------------------------------------------
// Scatto automatico
// ---------------------------------------------------------------------------

/// Adattatore dello scatto automatico sul motore
/// [`scannio_vision::autocap`]: scatta al cambio di contenuto (pagina
/// girata, foglio nuovo), mai due volte sullo stesso, mai con la mano in
/// movimento.
pub struct Trigger {
    eng: AutoCapture,
    t0: Instant,
    fired_at: Option<Instant>,
}

impl Trigger {
    pub fn new() -> Self {
        Self { eng: AutoCapture::new(AutoConfig::default()), t0: Instant::now(), fired_at: None }
    }

    pub fn mark_fired(&mut self) {
        self.fired_at = Some(Instant::now());
    }

    /// Lo scatto appena dato aveva una mano sulla pagina: annullato, si
    /// aspetta che la mano si sposti.
    pub fn reject_hand(&mut self) {
        self.eng.reject_hand();
        self.fired_at = None;
    }

    /// Restituisce l'indicazione e se scattare ora.
    pub fn feed(&mut self, small: &Gray, det: Option<&Detection>, book: bool, auto: bool, hold: f32) -> (Guide, bool) {
        // Fuori dall'automatico (o cambiando modo) si riparte da zero: la
        // pagina sotto la camera non risulta già acquisita.
        if !auto || self.eng.cfg.book != book {
            let fired_at = self.fired_at;
            *self = Trigger::new();
            self.fired_at = fired_at;
            self.eng.cfg.book = book;
            if !auto {
                return (if self.just_fired() { Guide::Fired } else { Guide::Manual }, false);
            }
        }
        self.eng.cfg.settle_ms = (hold * 1000.0) as u64;
        let step = self.eng.update(self.t0.elapsed().as_millis() as u64, small, det);
        if step.fire {
            self.mark_fired();
            return (Guide::Fired, true);
        }
        let g = match step.state {
            AutoState::Empty => Guide::NoPage,
            AutoState::Moving => Guide::Moving,
            AutoState::HandOnPage => Guide::Hand,
            AutoState::Settling { progress } => Guide::Holding(progress),
            AutoState::Captured if self.just_fired() => Guide::Fired,
            AutoState::Captured => Guide::Turn,
        };
        (g, false)
    }

    fn just_fired(&self) -> bool {
        self.fired_at.is_some_and(|t| t.elapsed() < Duration::from_millis(700))
    }
}

/// Piega dello spread nell'anteprima: rettifica il quad e cerca la valle.
/// Restituisce la linea e la confidenza (0..1; ≥ 0,5 = ombra netta).
pub fn gutter_line(small: &Gray, quad: &Quad) -> Option<([P; 2], f32)> {
    let (qw, qh) = quad.size_estimate();
    let w = 480usize;
    let h = ((w as f32 * qh / qw.max(1.0)).round() as usize).clamp(32, 1200);
    let m = H::from_rect_to_quad(w as f32, h as f32, quad)?;
    let view = remap_gray(small, w, h, 255, |x, y| {
        let p = m.apply(P::new(x, y));
        (p.x, p.y)
    });
    let g = scannio_vision::book::find_gutter(&view)?;
    Some(([m.apply(P::new(g.x, 0.0)), m.apply(P::new(g.x, h as f32))], g.confidence))
}

// ---------------------------------------------------------------------------
// Camera
// ---------------------------------------------------------------------------

pub fn camera_thread(shared: Arc<Shared>, tx: Sender<Msg>, jobs: Sender<Job>, ctx: egui::Context) {
    let send = |m: Msg| {
        let _ = tx.send(m);
        ctx.request_repaint();
    };
    let mut camera: Option<scannio_capture::LiveCamera> = None;
    let mut trigger = Trigger::new();
    let mut lamp_applied: Option<bool> = None;
    let mut smoothed: Option<[P; 4]> = None;
    let mut pending_jump: Option<[P; 4]> = None;
    let mut smoothed_spread: Option<scannio_vision::SpreadDetection> = None;
    let mut prev = Instant::now();
    // Libro riconosciuto in modo Fogli: si passa a Libro da soli una volta;
    // se poi l'utente torna a Fogli, la scelta è sua.
    let mut auto_book = false;
    let mut book_declined = false;
    loop {
        let (device, mode, auto, hold, lamp, shoot, restart) = {
            let mut c = shared.ctl.lock().unwrap();
            if c.shutdown {
                break;
            }
            let shoot = std::mem::take(&mut c.shoot);
            let restart = std::mem::take(&mut c.restart);
            (c.device.clone(), c.mode, c.auto && c.active, c.speed.hold(), c.lamp, shoot, restart)
        };
        if restart {
            camera = None;
        }
        if camera.is_none() {
            let cfg = scannio_capture::CaptureConfig { device: device.clone(), width: 3264, height: 2448, fps: 8, ffmpeg: None };
            match scannio_capture::LiveCamera::open(&cfg, 640) {
                Ok(cam) => {
                    send(Msg::CamReady(format!("{}×{}", cam.config().width, cam.config().height)));
                    camera = Some(cam);
                    lamp_applied = None;
                    trigger = Trigger::new();
                }
                Err(e) => {
                    send(Msg::CamError(format!("{e:#}")));
                    std::thread::sleep(Duration::from_millis(1500));
                    continue;
                }
            }
        }
        let cam = camera.as_mut().unwrap();
        if lamp_applied != Some(lamp) {
            // Con la lampada spenta la camera alza esposizione e guadagno.
            if let Err(e) = scannio_capture::set_lamp(cam.config().device.as_deref(), lamp) {
                log::warn!("lampada: {e:#}");
            }
            lamp_applied = Some(lamp);
        }
        // Sempre l'ultimo fotogramma: quelli arrivati durante l'analisi
        // precedente sono già stati scartati dal thread di lettura.
        let pv = match cam.next() {
            Ok(p) => p,
            Err(e) => {
                send(Msg::CamError(format!("cattura: {e:#}")));
                camera = None;
                continue;
            }
        };
        let small = Gray::from_rgb(&pv.image);
        if auto_book && mode == Mode::Sheets {
            book_declined = true;
        }
        let cfg = scannio_vision::DetectConfig::default();
        let mut spread_det: Option<scannio_vision::SpreadDetection> = None;
        let mut det = if mode == Mode::Book {
            spread_det = scannio_vision::detect_spread_detailed(&small, &cfg).filter(|s| s.confidence >= 0.2);
            spread_det
                .as_ref()
                .map(|s| Detection { quad: s.quad, confidence: s.confidence, method: scannio_vision::Method::Paper })
                .or_else(|| scannio_vision::detect_page(&small, &cfg).filter(|d| d.confidence >= 0.2))
        } else {
            scannio_vision::detect_page(&small, &cfg).filter(|d| d.confidence >= 0.2)
        };
        // Modo Fogli ma sotto c'è un libro aperto (riquadro orizzontale con la
        // piega in ombra al centro): si divide già da questo scatto.
        let mut mode = mode;
        if mode == Mode::Sheets && !book_declined {
            if let Some(d) = &det {
                let (w, h) = d.quad.size_estimate();
                if w > 1.15 * h && gutter_line(&small, &d.quad).is_some_and(|(_, c)| c >= 0.5) {
                    log::info!("libro aperto riconosciuto: modo Libro");
                    auto_book = true;
                    mode = Mode::Book;
                    shared.ctl.lock().unwrap().mode = Mode::Book;
                    send(Msg::BookDetected);
                    spread_det = scannio_vision::detect_spread_detailed(&small, &cfg).filter(|s| s.confidence >= 0.2);
                    det = spread_det
                        .as_ref()
                        .map(|s| Detection { quad: s.quad, confidence: s.confidence, method: scannio_vision::Method::Paper })
                        .or_else(|| scannio_vision::detect::detect_spread(&small, &cfg).filter(|d| d.confidence >= 0.2))
                        .or(det);
                }
            }
        }
        let (mut guide, auto_fire) = trigger.feed(&small, det.as_ref(), mode == Mode::Book, auto, hold);
        if shoot {
            trigger.mark_fired();
            guide = Guide::Fired;
        }
        // Lo scatto usa il fotogramma appena giudicato fermo, non uno nuovo.
        let mut frame = None;
        if shoot || auto_fire {
            match pv.full() {
                Ok(f) => frame = Some(f),
                Err(e) => log::warn!("decodifica dello scatto: {e:#}"),
            }
        }
        if let (true, Some(f), Some(d)) = (auto_fire && !shoot, &frame, &det) {
            let k = f.w as f32 / small.w as f32;
            let s = |p: P| P::new(p.x * k, p.y * k);
            let q = Quad::new(s(d.quad.tl), s(d.quad.tr), s(d.quad.br), s(d.quad.bl));
            let skin = skin_fraction(f, &q, mode == Mode::Book);
            if skin > 0.012 {
                log::info!("scatto annullato: mano sulla pagina ({:.1}% pelle)", skin * 100.0);
                trigger.reject_hand();
                guide = Guide::Hand;
                frame = None;
            }
        }

        // Filtro esponenziale: il riquadro mostrato non deve tremare.
        let shown_spread = spread_det.map(|s| {
            let sm = match &smoothed_spread {
                Some(prev_s) if prev_s.max_vertex_delta(&s) < 10.0 => prev_s.lerp(&s, 0.35),
                _ => s,
            };
            smoothed_spread = Some(sm.clone());
            sm
        });
        if shown_spread.is_none() {
            smoothed_spread = None;
        }
        let shown = shown_spread.as_ref().map(|s| s.quad).or_else(|| {
            det.as_ref().map(|d| {
                let c = d.quad.corners();
                let sm = match smoothed {
                    Some(p) => {
                        let max_d = c.iter().zip(p.iter()).map(|(a, b)| a.dist(*b)).fold(0.0f32, f32::max);
                        if max_d < 1.5 {
                            pending_jump = None;
                            p
                        } else if max_d < 12.0 {
                            pending_jump = None;
                            std::array::from_fn(|i| p[i].lerp(c[i], 0.28))
                        } else if let Some(pj) = pending_jump {
                            // Conferma su 2 fotogrammi consecutivi prima di saltare
                            // (scarta glitch isolati di un solo fotogramma).
                            let pj_d = c.iter().zip(pj.iter()).map(|(a, b)| a.dist(*b)).fold(0.0f32, f32::max);
                            if pj_d < 12.0 {
                                pending_jump = None;
                                c
                            } else {
                                pending_jump = Some(c);
                                p
                            }
                        } else {
                            pending_jump = Some(c);
                            p
                        }
                    }
                    None => {
                        pending_jump = None;
                        c
                    }
                };
                smoothed = Some(sm);
                Quad::new(sm[0], sm[1], sm[2], sm[3])
            })
        });
        if det.is_none() {
            smoothed = None;
            pending_jump = None;
        }
        let gutter = if mode == Mode::Book && shown_spread.is_none() {
            shown.as_ref().and_then(|q| gutter_line(&small, q)).map(|(g, _)| g)
        } else {
            None
        };
        let now = Instant::now();
        let fps = 1.0 / now.duration_since(prev).as_secs_f32().max(1e-3);
        prev = now;
        send(Msg::Live { image: pv.image.clone(), quad: shown, spread: shown_spread, gutter, guide, fps });

        if let Some(frame) = frame {
            let (doc, replace, effect) = {
                let mut c = shared.ctl.lock().unwrap();
                (c.doc, c.retake.take(), c.effect)
            };
            // Su disco subito, prima della coda: un crash durante
            // l'elaborazione non perde lo scatto (si riprende al riavvio).
            let jpeg = match pv.jpeg() {
                Some(j) => Ok(j.to_vec()),
                None => scannio_export::encode_jpeg(&frame, 95),
            };
            let original = jpeg
                .and_then(|j| Project::store_pending(&shared.dir, &j, &job_note(mode, doc, effect)))
                .map_err(|e| log::warn!("scatto non salvato subito: {e:#}"))
                .ok();
            shared.pending.fetch_add(1, Ordering::SeqCst);
            let _ = jobs.send(Job { frame, original, mode, doc, replace, effect });
        }
    }
    if let Some(cam) = &camera {
        let _ = scannio_capture::set_lamp(cam.config().device.as_deref(), false);
    }
}

// ---------------------------------------------------------------------------
// Coda di elaborazione
// ---------------------------------------------------------------------------

pub fn process_thread(shared: Arc<Shared>, rx: Receiver<Job>, tx: Sender<Msg>, ctx: egui::Context) {
    let mut scanner = Scanner::new(ScanOptions { dpi: shared.dpi, skip_duplicates: true, ..Default::default() });
    for job in rx {
        scanner.options.book = job.mode == Mode::Book;
        scanner.options.effect = job.effect;
        // La deduplica nello scatto automatico è già gestita da AutoCapture
        // con NCC per tessere; qui non bisogna mai scartare pagine reali.
        scanner.options.skip_duplicates = false;
        let t = Instant::now();
        // Originale (JPEG q95) in parallelo all'elaborazione, se la camera
        // non l'ha già salvato.
        let (pages, original) = match job.original.clone() {
            Some(o) => (scanner.scan_frame(&job.frame), Ok(o)),
            None => std::thread::scope(|s| {
                let orig = s.spawn(|| Project::store_original(&shared.dir, &job.frame));
                let pages = scanner.scan_frame(&job.frame);
                (pages, orig.join().unwrap_or_else(|_| Err(anyhow::anyhow!("thread"))))
            }),
        };
        let msg = match (pages, original) {
            (Ok(pages), Ok(original)) if !pages.is_empty() => {
                let thumbs = pages.iter().map(|p| shrink(&p.image, THUMB)).collect();
                log::info!("scatto elaborato in {} ms", t.elapsed().as_millis());
                Msg::Captured { job_doc: job.doc, mode: job.mode, replace: job.replace, original, pages, thumbs, effect: job.effect }
            }
            (Ok(_), Ok(original)) => {
                Project::drop_pending(&shared.dir, &original);
                Msg::Dropped("Pagina uguale alla precedente: ignorata".into())
            }
            (Err(e), original) => {
                if let Ok(o) = original {
                    Project::drop_pending(&shared.dir, &o);
                }
                Msg::Error(format!("Elaborazione non riuscita: {e:#}"))
            }
            (_, Err(e)) => Msg::Error(format!("Elaborazione non riuscita: {e:#}")),
        };
        let _ = tx.send(msg);
        shared.pending.fetch_sub(1, Ordering::SeqCst);
        ctx.request_repaint();
    }
}

// ---------------------------------------------------------------------------
// Rielaborazione (editor, rotazioni, applica a tutto)
// ---------------------------------------------------------------------------

pub fn render_thread(shared: Arc<Shared>, rx: Receiver<RenderJob>, tx: Sender<Msg>, ctx: egui::Context) {
    // Ultimo originale decodificato, intero e ridotto per le anteprime.
    let mut cache: Option<(String, Rgb, Rgb, f32)> = None;
    while let Ok(first) = rx.recv() {
        let mut jobs = vec![first];
        while let Ok(j) = rx.try_recv() {
            jobs.push(j);
        }
        // Le anteprime superate da una richiesta successiva non servono più;
        // dei render completi conta l'ultimo per pagina.
        let last = jobs.len() - 1;
        let mut keep: Vec<RenderJob> = Vec::new();
        for (i, j) in jobs.into_iter().enumerate() {
            if !j.full && i != last {
                continue;
            }
            if j.full {
                if let Some(k) = keep.iter().position(|k| k.full && k.page.id == j.page.id) {
                    keep.remove(k);
                    shared.rendering.fetch_sub(1, Ordering::SeqCst);
                }
            }
            keep.push(j);
        }
        for job in keep {
            if cache.as_ref().map(|c| &c.0) != Some(&job.page.original) {
                match project::load_jpeg(&shared.dir.join(&job.page.original)) {
                    Ok(frame) => {
                        let (small, s) = project::preview_frame(&frame, 1400);
                        cache = Some((job.page.original.clone(), frame, small, s));
                    }
                    Err(e) => {
                        let _ = tx.send(Msg::Error(format!("Originale non leggibile: {e:#}")));
                        if job.full {
                            shared.rendering.fetch_sub(1, Ordering::SeqCst);
                        }
                        continue;
                    }
                }
            }
            let (_, frame, small, s) = cache.as_ref().unwrap();
            if job.full {
                let img = project::render_page(frame, 1.0, &job.page, shared.dpi);
                let res = scannio_export::encode_jpeg(&img, 92).and_then(|j| Project::write_page_jpeg(&shared.dir, &j));
                match res {
                    Ok(rel) => {
                        let _ = tx.send(Msg::Rendered {
                            size: (img.w, img.h),
                            thumb: shrink(&img, THUMB),
                            display: shrink(&img, DISPLAY),
                            page: job.page,
                            rel,
                        });
                    }
                    Err(e) => {
                        let _ = tx.send(Msg::Error(format!("Salvataggio non riuscito: {e:#}")));
                    }
                }
                shared.rendering.fetch_sub(1, Ordering::SeqCst);
            } else {
                let img = project::render_page(small, *s, &job.page, shared.dpi);
                let _ = tx.send(Msg::Preview { page: job.page.id, seq: job.seq, image: img });
            }
            ctx.request_repaint();
        }
    }
}

// ---------------------------------------------------------------------------
// Caricamento immagini
// ---------------------------------------------------------------------------

pub fn loader_thread(dir: PathBuf, rx: Receiver<Load>, tx: Sender<Msg>, ctx: egui::Context) {
    for Load::Image { rel, max } in rx {
        match image::open(dir.join(&rel)) {
            Ok(img) => {
                let t = img.thumbnail(max, max).to_rgb8();
                let image = Rgb::from_vec(t.width() as usize, t.height() as usize, t.into_raw());
                let _ = tx.send(Msg::Image { rel, max, image });
            }
            Err(e) => log::warn!("{rel}: {e}"),
        }
        ctx.request_repaint();
    }
}
