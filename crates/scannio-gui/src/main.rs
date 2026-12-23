//! Interfaccia grafica di `scannio`: digitalizzazione rapida di libri e fogli.
//!
//! Tre viste dalla barra in alto: **Scansione** (anteprima live, scatto
//! automatico, coda di elaborazione), **Revisione** (griglia per documento,
//! trascina per riordinare) ed **Editor** (angoli, effetto, tono). Tutto è
//! salvato in un progetto su disco (`scannio_scan::project`).
//!
//! Opzioni: `--demo` (nessuna camera, pagine di esempio),
//! `--project <dir>`, `--screenshot <png> [--view scan|review|editor|export]
//! [--loupe] [--shoot]` per le catture dell'interfaccia.

mod editor;
mod review;
mod scan;
mod theme;
mod workers;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use eframe::egui::{self, Color32, ColorImage, RichText, TextureHandle, Vec2};
use scannio_core::geom::{Quad, P};
use scannio_core::image::Rgb;
use scannio_core::types::Effect;
use scannio_scan::project::{Document, ExportFormat, Project, Side};
use theme::*;
use workers::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum View {
    Scan,
    Review,
    Editor,
}

pub enum CamState {
    Waiting,
    Ready(String),
    Error(String),
}

pub struct ExportDlg {
    format: ExportFormat,
    ocr: bool,
    folder: String,
    docs: BTreeSet<u64>,
    running: bool,
    results: Vec<Result<PathBuf, String>>,
    cancel: Arc<AtomicBool>,
    started: Instant,
    ocr_done: usize,
    ocr_total: usize,
    /// Documento in scrittura e totale, finito l'OCR.
    writing: Option<(usize, usize)>,
}

/// Tempo rimanente stimato dal ritmo tenuto finora.
fn eta_label(elapsed: Duration, done: usize, total: usize) -> String {
    if done < 3 || done >= total {
        return "stima del tempo…".to_string();
    }
    let secs = elapsed.as_secs_f32() / done as f32 * (total - done) as f32;
    if secs < 60.0 {
        "meno di un minuto".to_string()
    } else {
        format!("circa {} min", (secs / 60.0).ceil() as u32)
    }
}

pub struct Shot {
    path: PathBuf,
    started: Instant,
    frames: u32,
    shoot: bool,
    shot_fired: bool,
    export: bool,
}

pub struct App {
    shared: Arc<Shared>,
    tx: Sender<Msg>,
    ctx: egui::Context,
    pub loupe_demo: bool,
    rx: Receiver<Msg>,
    jobs: Sender<Job>,
    renders: Sender<RenderJob>,
    loads: Sender<Load>,
    pub project: Project,
    undo: Vec<Vec<Document>>,
    dirty: bool,
    last_save: Instant,
    pub view: View,
    demo: bool,
    ocr_available: bool,

    // Scansione
    live: Option<TextureHandle>,
    live_size: Vec2,
    live_quad: Option<Quad>,
    live_spread: Option<scannio_vision::SpreadDetection>,
    live_gutter: Option<[P; 2]>,
    guide: Guide,
    fps: f32,
    cam: CamState,
    devices: Vec<String>,
    device_index: usize,
    mode: Mode,
    auto: bool,
    speed: Speed,
    lamp: bool,
    effect: Effect,
    scan_doc: u64,
    flash: Option<Instant>,

    // Immagini: (percorso relativo, lato massimo) → texture
    tex: HashMap<(String, u32), TextureHandle>,
    requested: HashSet<(String, u32)>,

    // Revisione
    selected: BTreeSet<u64>,
    anchor: Option<u64>,
    renaming: Option<(u64, String, bool)>,
    /// Pagine con un render completo in corso.
    busy: HashSet<u64>,
    ocr_running: HashSet<u64>,

    editor: Option<editor::Editor>,
    export: Option<ExportDlg>,
    toast: Option<(String, Color32, Instant)>,
    shot: Option<Shot>,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>, args: &Args) -> Result<Self> {
        theme::apply(&cc.egui_ctx);
        let ctx = cc.egui_ctx.clone();
        let dir = args.project.clone();
        if args.demo {
            let _ = std::fs::remove_dir_all(&dir);
        }
        let mut project = Project::open_or_create(&dir)?;
        // Scatti rimasti a metà (crash, chiusura durante l'elaborazione):
        // si rimettono in coda invece di cancellarli.
        let recover = project.pending_shots();
        let recover_count = recover.len();
        project.collect_garbage();
        let scan_doc = match project.documents.last() {
            Some(d) => d.id,
            None => project.new_document(""),
        };
        let devices = if args.demo {
            Vec::new()
        } else {
            scannio_capture::list_devices(None).map(|d| d.into_iter().map(|d| d.name).collect()).unwrap_or_default()
        };
        let device_index = devices.iter().position(|d| d.to_ascii_lowercase().contains("iriscan")).unwrap_or(0);
        let shared = Arc::new(Shared {
            ctl: Mutex::new(CamCtl {
                device: devices.get(device_index).cloned(),
                mode: Mode::Sheets,
                // Si parte in pausa: lo scatto automatico lo avvia l'utente.
                auto: false,
                active: true,
                speed: Speed::Fast,
                lamp: true,
                shoot: false,
                restart: false,
                shutdown: false,
                doc: scan_doc,
                retake: None,
                effect: Effect::Color,
            }),
            pending: Default::default(),
            rendering: Default::default(),
            dir: dir.clone(),
            dpi: project.dpi,
        });
        let (tx, rx) = channel();
        let (jobs, jobs_rx) = channel();
        let (renders, renders_rx) = channel();
        let (loads, loads_rx) = channel();
        {
            let (s, t, c) = (shared.clone(), tx.clone(), ctx.clone());
            std::thread::spawn(move || process_thread(s, jobs_rx, t, c));
            let (s, t, c) = (shared.clone(), tx.clone(), ctx.clone());
            std::thread::spawn(move || render_thread(s, renders_rx, t, c));
            let (d, t, c) = (dir.clone(), tx.clone(), ctx.clone());
            std::thread::spawn(move || loader_thread(d, loads_rx, t, c));
        }
        if !recover.is_empty() {
            log::info!("ripristino di {} scatti non elaborati", recover.len());
            shared.pending.fetch_add(recover.len(), Ordering::SeqCst);
            let (s, j) = (shared.clone(), jobs.clone());
            std::thread::spawn(move || {
                for (rel, note) in recover {
                    let job = image::open(s.dir.join(&rel)).ok().zip(workers::parse_job_note(&note)).map(|(img, (mode, doc, effect))| {
                        let rgb = img.to_rgb8();
                        let frame = Rgb::from_vec(rgb.width() as usize, rgb.height() as usize, rgb.into_raw());
                        Job { frame, original: Some(rel.clone()), mode, doc, replace: None, effect }
                    });
                    match job {
                        Some(job) => {
                            let _ = j.send(job);
                        }
                        None => {
                            Project::drop_pending(&s.dir, &rel);
                            s.pending.fetch_sub(1, Ordering::SeqCst);
                        }
                    }
                }
            });
        }
        let recovered = recover_count;
        if args.demo {
            demo_feed(&shared, &tx, &jobs, &mut project, &ctx);
        } else {
            let (s, t, j, c) = (shared.clone(), tx.clone(), jobs.clone(), ctx.clone());
            std::thread::spawn(move || camera_thread(s, t, j, c));
        }
        let view = match args.view.as_deref() {
            Some("review") | Some("export") => View::Review,
            Some("editor") => View::Editor,
            _ => View::Scan,
        };
        let mut app = Self {
            shared,
            tx,
            ctx,
            loupe_demo: args.loupe,
            rx,
            jobs,
            renders,
            loads,
            project,
            undo: Vec::new(),
            dirty: true,
            last_save: Instant::now(),
            view,
            demo: args.demo,
            ocr_available: scannio_ocr::is_available(&Default::default()),
            live: None,
            live_size: Vec2::new(4.0, 3.0),
            live_quad: None,
            live_spread: None,
            live_gutter: None,
            guide: Guide::Manual,
            fps: 0.0,
            cam: CamState::Waiting,
            devices,
            device_index,
            mode: Mode::Sheets,
            auto: false,
            speed: Speed::Fast,
            lamp: true,
            effect: Effect::Color,
            scan_doc,
            flash: None,
            tex: HashMap::new(),
            requested: HashSet::new(),
            selected: BTreeSet::new(),
            anchor: None,
            renaming: None,
            busy: HashSet::new(),
            ocr_running: HashSet::new(),
            editor: None,
            export: None,
            toast: None,
            shot: args.screenshot.clone().map(|path| Shot { path, started: Instant::now(), frames: 0, shoot: args.shoot, shot_fired: false, export: args.view.as_deref() == Some("export") }),
        };
        app.mode = match args.mode.as_deref() {
            Some("book") => Mode::Book,
            Some("duplex") => Mode::Duplex,
            _ => Mode::Sheets,
        };
        app.ctl().mode = app.mode;
        if args.loupe {
            app.view = View::Editor;
        }
        if recovered > 0 {
            app.toast(format!("Ripristinati {recovered} scatti rimasti da elaborare"), OK);
        }
        Ok(app)
    }

    // -- servizi comuni -------------------------------------------------------

    pub fn ctl(&self) -> std::sync::MutexGuard<'_, CamCtl> {
        self.shared.ctl.lock().unwrap()
    }

    pub fn pending(&self) -> usize {
        self.shared.pending.load(Ordering::SeqCst)
    }

    pub fn toast(&mut self, text: impl Into<String>, color: Color32) {
        self.toast = Some((text.into(), color, Instant::now()));
    }

    /// Istantanea del modello prima di una modifica (Ctrl+Z).
    pub fn checkpoint(&mut self) {
        self.undo.push(self.project.documents.clone());
        if self.undo.len() > 100 {
            self.undo.remove(0);
        }
        self.dirty = true;
    }

    /// I file dei render precedenti restano finché il programma è aperto:
    /// l'istantanea è sempre coerente, nessuna rielaborazione serve.
    pub fn undo(&mut self) {
        match self.undo.pop() {
            Some(docs) => {
                self.project.documents = docs;
                self.dirty = true;
                if let Some(ed) = &mut self.editor {
                    ed.resync(&self.project);
                }
                self.selected.retain(|id| self.project.page(*id).is_some());
                self.toast("Annullato", MUTED);
            }
            None => self.toast("Niente da annullare", MUTED),
        }
    }

    /// Avvia o mette in pausa lo scatto automatico.
    pub fn set_auto(&mut self, on: bool) {
        self.auto = on;
        self.ctl().auto = on;
        self.toast(if on { "Scatto automatico avviato" } else { "Scatto automatico in pausa" }, if on { OK } else { MUTED });
    }

    /// Fine della sessione: pausa e revisione delle pagine.
    pub fn finish_session(&mut self) {
        self.set_auto(false);
        self.view = View::Review;
    }

    pub fn shoot(&mut self) {
        if self.demo {
            demo_shoot(self);
        } else {
            self.ctl().shoot = true;
        }
        self.flash = Some(Instant::now());
    }

    /// Texture di un'immagine del progetto; la chiede al caricatore se manca.
    pub fn texture(&mut self, rel: &str, max: u32) -> Option<TextureHandle> {
        let key = (rel.to_string(), max);
        if let Some(t) = self.tex.get(&key) {
            return Some(t.clone());
        }
        // Una versione più grande già caricata va bene lo stesso.
        if let Some(t) = self.tex.iter().find(|((r, m), _)| r == rel && *m > max).map(|(_, t)| t.clone()) {
            return Some(t);
        }
        if self.requested.insert(key) {
            let _ = self.loads.send(Load::Image { rel: rel.to_string(), max });
        }
        None
    }

    fn put_texture(&mut self, ctx: &egui::Context, rel: String, max: u32, image: &Rgb) {
        let t = ctx.load_texture(&rel, to_color(image), egui::TextureOptions::LINEAR);
        self.requested.remove(&(rel.clone(), max));
        self.tex.insert((rel, max), t);
    }

    /// Rielaborazione completa di una pagina con i suoi parametri attuali.
    pub fn rerender(&mut self, id: u64) {
        if let Some(p) = self.project.page(id) {
            self.shared.rendering.fetch_add(1, Ordering::SeqCst);
            self.busy.insert(id);
            let _ = self.renders.send(RenderJob { page: p.clone(), full: true, seq: 0 });
        }
    }

    pub fn request_preview(&mut self, page: &scannio_scan::project::Page, seq: u64) {
        let _ = self.renders.send(RenderJob { page: page.clone(), full: false, seq });
    }

    /// Pagine selezionate nell'ordine del progetto.
    pub fn selection(&self) -> Vec<u64> {
        self.project.documents.iter().flat_map(|d| &d.pages).map(|p| p.id).filter(|id| self.selected.contains(id)).collect()
    }

    pub fn rotate(&mut self, ids: &[u64], quarters: u8) {
        if ids.is_empty() {
            return;
        }
        self.checkpoint();
        for &id in ids {
            if let Some(p) = self.project.page_mut(id) {
                p.edit.rotate = (p.edit.rotate + quarters) % 4;
            }
            self.rerender(id);
        }
        if let Some(ed) = &mut self.editor {
            ed.resync(&self.project);
        }
    }

    pub fn delete(&mut self, ids: &[u64]) {
        if ids.is_empty() {
            return;
        }
        self.checkpoint();
        let n = self.project.take_pages(ids).len();
        self.selected.clear();
        self.toast(format!("{n} {} eliminat{} · Ctrl+Z per annullare", if n == 1 { "pagina" } else { "pagine" }, if n == 1 { "a" } else { "e" }), MUTED);
    }

    pub fn retake(&mut self, id: u64) {
        self.ctl().retake = Some(id);
        self.view = View::Scan;
    }

    pub fn set_scan_doc(&mut self, doc: u64) {
        self.scan_doc = doc;
        self.ctl().doc = doc;
    }

    pub fn new_scan_document(&mut self) {
        self.checkpoint();
        let id = self.project.new_document("");
        self.set_scan_doc(id);
        self.toast("Nuovo documento: gli scatti vanno qui", ACCENT);
    }

    /// Avvia l'OCR della prima pagina per proporre un nome.
    pub fn ocr_for_name(&mut self, doc: u64) {
        let Some(page) = self.project.doc(doc).and_then(|d| d.pages.first()).cloned() else { return };
        if !self.ocr_available || !page.words.is_empty() || !self.ocr_running.insert(page.id) {
            return;
        }
        let path = self.project.path(&page.rendered);
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let msg = scannio_scan::project::load_jpeg(&path)
                .and_then(|img| scannio_scan::project::ocr_words(&img, &Default::default()))
                .map(|(words, text)| Msg::Ocr { page: page.id, words, text })
                .unwrap_or_else(|e| Msg::Error(format!("OCR: {e:#}")));
            let _ = tx.send(msg);
        });
    }

    pub fn open_export(&mut self) {
        let docs = self.project.documents.iter().filter(|d| !d.pages.is_empty()).map(|d| d.id).collect();
        let folder = self.export.as_ref().map(|e| e.folder.clone()).unwrap_or_else(|| default_export_dir().display().to_string());
        self.export = Some(ExportDlg { format: ExportFormat::Pdf, ocr: self.ocr_available, folder, docs, running: false, results: Vec::new(), cancel: Arc::default(), started: Instant::now(), ocr_done: 0, ocr_total: 0, writing: None });
    }

    fn start_export(&mut self) {
        let Some(dlg) = &mut self.export else { return };
        let mut project = self.project.clone();
        let (docs, format, folder) = (dlg.docs.iter().copied().collect::<Vec<_>>(), dlg.format, PathBuf::from(&dlg.folder));
        let run_ocr = dlg.ocr && format == ExportFormat::Pdf;
        let total: usize = if run_ocr { docs.iter().map(|&d| project.ocr_pending(d)).sum() } else { 0 };
        let cancel = Arc::new(AtomicBool::new(false));
        dlg.running = true;
        dlg.results.clear();
        dlg.cancel = cancel.clone();
        dlg.started = Instant::now();
        dlg.ocr_done = 0;
        dlg.ocr_total = total;
        dlg.writing = None;
        let tx = self.tx.clone();
        let ctx = self.ctx.clone();
        std::thread::spawn(move || {
            let cfg = scannio_ocr::OcrConfig::default();
            let (mut done, mut failed) = (0usize, 0usize);
            for &d in docs.iter().filter(|_| run_ocr) {
                let r = project.ensure_ocr(d, &cfg, &mut |p| {
                    done += 1;
                    let page = (!p.words.is_empty()).then(|| (p.id, p.rendered.clone(), p.words.clone(), p.text.clone()));
                    let _ = tx.send(Msg::ExportOcr { done, total, page });
                    ctx.request_repaint();
                    !cancel.load(Ordering::Relaxed)
                });
                match r {
                    Ok(n) => failed += n,
                    Err(e) => {
                        log::warn!("OCR non eseguito: {e:#}");
                        failed += project.ocr_pending(d);
                    }
                }
            }
            let results = if cancel.load(Ordering::Relaxed) {
                vec![Err("Esportazione interrotta: il testo già riconosciuto resta salvato.".to_string())]
            } else {
                docs.iter()
                    .enumerate()
                    .map(|(i, &d)| {
                        let _ = tx.send(Msg::ExportWriting(i + 1, docs.len()));
                        ctx.request_repaint();
                        project.export(d, format, &folder, None).map_err(|e| format!("{e:#}"))
                    })
                    .collect()
            };
            let _ = tx.send(Msg::Exported { results, failed });
            ctx.request_repaint();
        });
    }

    // -- messaggi dai thread ------------------------------------------------

    fn drain(&mut self, ctx: &egui::Context) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                Msg::Live { image, quad, spread, gutter, guide, fps } => {
                    let color = ColorImage::from_rgb([image.w, image.h], &image.data);
                    self.live_size = Vec2::new(image.w as f32, image.h as f32);
                    match &mut self.live {
                        Some(t) => t.set(color, egui::TextureOptions::LINEAR),
                        None => self.live = Some(ctx.load_texture("live", color, egui::TextureOptions::LINEAR)),
                    }
                    self.live_quad = quad;
                    self.live_spread = spread;
                    self.live_gutter = gutter;
                    if guide == Guide::Fired && self.guide != Guide::Fired {
                        self.flash = Some(Instant::now());
                    }
                    self.guide = guide;
                    self.fps = fps;
                    if !matches!(self.cam, CamState::Ready(_)) {
                        self.cam = CamState::Ready(String::new());
                    }
                }
                Msg::CamReady(s) => self.cam = CamState::Ready(s),
                Msg::BookDetected => {
                    self.mode = Mode::Book;
                    self.toast("Libro aperto riconosciuto: le pagine vengono divise", OK);
                }
                Msg::CamError(e) => self.cam = CamState::Error(e),
                Msg::Captured { job_doc, mode, replace, original, pages, thumbs, effect } => {
                    self.apply_capture(ctx, job_doc, mode, replace, &original, &pages, &thumbs, effect);
                }
                Msg::Dropped(s) => self.toast(s, WARN),
                Msg::Image { rel, max, image } => self.put_texture(ctx, rel, max, &image),
                Msg::Preview { page, seq, image } => {
                    if let Some(ed) = &mut self.editor {
                        ed.on_preview(ctx, page, seq, &image);
                    }
                }
                Msg::Rendered { page, rel, size, thumb, display } => {
                    self.busy.remove(&page.id);
                    // Applicato solo se nel frattempo i parametri non sono cambiati.
                    let current = self.project.page(page.id).map(|p| (p.quad, p.edit));
                    if current == Some((page.quad, page.edit)) {
                        self.put_texture(ctx, rel.clone(), THUMB, &thumb);
                        self.put_texture(ctx, rel.clone(), DISPLAY, &display);
                        let _ = self.project.set_rendered(page.id, rel, size);
                        self.dirty = true;
                        if let Some(ed) = &mut self.editor {
                            ed.on_rendered(&self.project, page.id);
                        }
                    }
                }
                Msg::ExportOcr { done, total, page } => {
                    if let Some((id, rendered, words, text)) = page {
                        // Scartato se nel frattempo la pagina è stata rifatta.
                        if let Some(p) = self.project.page_mut(id).filter(|p| p.words.is_empty() && p.rendered == rendered) {
                            p.words = words;
                            p.text = text;
                        }
                    }
                    // Salvataggio a blocchi: il progetto col testo è grande.
                    if done % 20 == 0 || done == total {
                        self.dirty = true;
                    }
                    if let Some(d) = &mut self.export {
                        d.ocr_done = done;
                    }
                }
                Msg::ExportWriting(doc, docs) => {
                    if let Some(d) = &mut self.export {
                        d.writing = Some((doc, docs));
                    }
                }
                Msg::Exported { results, failed } => {
                    self.dirty = true;
                    let ok = results.iter().filter(|r| r.is_ok()).count();
                    if let Some(d) = &mut self.export {
                        d.running = false;
                        d.results = results;
                    }
                    if failed > 0 {
                        self.toast(format!("Esportati {ok} documenti, OCR non riuscito su {failed} pagine"), WARN);
                    } else if ok > 0 {
                        self.toast(format!("Esportati {ok} documenti"), OK);
                    }
                }
                Msg::Ocr { page, words, text } => {
                    self.ocr_running.remove(&page);
                    if let Some(p) = self.project.page_mut(page) {
                        p.words = words;
                        p.text = text;
                        self.dirty = true;
                    }
                    let doc = self.project.locate(page).map(|l| l.0);
                    if let (Some((rdoc, name, untouched)), Some(doc)) = (&mut self.renaming, doc) {
                        if *rdoc == doc && *untouched {
                            if let Some(s) = self.project.suggest_name(doc) {
                                *name = s;
                            }
                        }
                    }
                }
                Msg::Error(e) => self.toast(e, ERR),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_capture(
        &mut self,
        ctx: &egui::Context,
        doc: u64,
        mode: Mode,
        replace: Option<u64>,
        original: &str,
        pages: &[scannio_scan::ScannedPage],
        thumbs: &[Rgb],
        effect: Effect,
    ) {
        self.checkpoint();
        let doc = if self.project.doc(doc).is_some() { doc } else { self.project.new_document("") };
        // Riscatto: la nuova pagina prende il posto della vecchia (nel libro,
        // quella dello stesso lato).
        let (doc, index, pages): (u64, Option<usize>, Vec<_>) = match replace.and_then(|r| self.project.locate(r).map(|l| (r, l))) {
            Some((old, (d, i))) => {
                let side = self.project.page(old).map(|p| p.book_page).unwrap_or(0);
                let pick: Vec<_> = pages.iter().zip(thumbs).filter(|(p, _)| pages.len() == 1 || p.analysis.book_page == side).take(1).collect();
                self.project.take_pages(&[old]);
                (d, Some(i), pick)
            }
            None => (doc, None, pages.iter().zip(thumbs).collect()),
        };
        let side = match mode {
            Mode::Duplex => {
                let last = self.project.doc(doc).and_then(|d| d.pages.last()).map(|p| p.side);
                if last == Some(Side::Front) { Side::Back } else { Side::Front }
            }
            _ => Side::Sheet,
        };
        let scanned: Vec<_> = pages.iter().map(|(p, _)| (*p).clone()).collect();
        match self.project.add_scanned(doc, index, original, &scanned, side, effect) {
            Ok(ids) => {
                for (id, (_, thumb)) in ids.iter().zip(&pages) {
                    if let Some(rel) = self.project.page(*id).map(|p| p.rendered.clone()) {
                        self.put_texture(ctx, rel, THUMB, thumb);
                    }
                }
                if replace.is_some() {
                    self.toast("Pagina sostituita", OK);
                }
            }
            Err(e) => self.toast(format!("Salvataggio non riuscito: {e:#}"), ERR),
        }
    }

    // -- scorciatoie --------------------------------------------------------

    fn shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.wants_keyboard_input() {
            return;
        }
        if self.export.is_some() {
            if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                self.export = None;
            }
            return;
        }
        let (space, del, r, shift, save, undo, esc, left, right, enter, p) = ctx.input(|i| {
            (
                i.key_pressed(egui::Key::Space),
                i.key_pressed(egui::Key::Delete),
                i.key_pressed(egui::Key::R) && !i.modifiers.command,
                i.modifiers.shift,
                i.modifiers.command && i.key_pressed(egui::Key::S),
                i.modifiers.command && i.key_pressed(egui::Key::Z),
                i.key_pressed(egui::Key::Escape),
                i.key_pressed(egui::Key::ArrowLeft),
                i.key_pressed(egui::Key::ArrowRight),
                i.key_pressed(egui::Key::Enter),
                i.key_pressed(egui::Key::P),
            )
        });
        if space {
            self.shoot();
        }
        if p && self.view == View::Scan {
            self.set_auto(!self.auto);
        }
        if save {
            self.open_export();
        }
        if undo {
            self.undo();
        }
        let targets = match self.view {
            View::Editor => self.editor.as_ref().map(|e| vec![e.page]).unwrap_or_default(),
            _ => self.selection(),
        };
        if r {
            self.rotate(&targets, if shift { 3 } else { 1 });
        }
        if del {
            if self.view == View::Editor {
                editor::delete_current(self);
            } else {
                self.delete(&targets);
            }
        }
        if esc {
            if self.ctl().retake.take().is_some() {
                self.toast("Riscatto annullato", MUTED);
            } else if self.view == View::Editor {
                self.view = View::Review;
            } else {
                self.selected.clear();
            }
        }
        if self.view == View::Editor && (left || right) {
            editor::step(self, if left { -1 } else { 1 });
        }
        if self.view == View::Review && enter {
            if let Some(&id) = self.selection().first() {
                self.open_editor(id);
            }
        }
    }

    pub fn open_editor(&mut self, id: u64) {
        if self.project.page(id).is_some() {
            self.editor = Some(editor::Editor::new(&self.project, id));
            self.selected = [id].into();
            self.view = View::Editor;
        }
    }

    // -- barra in alto ------------------------------------------------------

    fn top_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("top")
            .exact_height(56.0)
            .frame(egui::Frame::default().fill(SURFACE).inner_margin(egui::Margin::symmetric(S4, 0.0)).stroke(egui::Stroke::new(1.0_f32, LINE)))
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.label(RichText::new("scannio").size(20.0).strong().color(TEXT));
                    if self.demo {
                        ui.label(RichText::new("DEMO").size(11.0).strong().color(WARN));
                    }
                    ui.add_space(S5);
                    let has_page = self.editor.is_some() || !self.selected.is_empty();
                    for (v, label, key) in [(View::Scan, "Scansione", "F1"), (View::Review, "Revisione", "F2"), (View::Editor, "Editor", "F3")] {
                        let on = self.view == v;
                        let enabled = v != View::Editor || has_page;
                        let text = RichText::new(label).size(15.0).color(if on { TEXT } else if enabled { MUTED } else { LINE });
                        let resp = ui.add_enabled(enabled, egui::Button::new(text).frame(false).min_size(Vec2::new(0.0, 56.0)));
                        let resp = resp.on_hover_text(key);
                        if on {
                            let r = resp.rect;
                            ui.painter().line_segment([r.left_bottom() + Vec2::new(0.0, -2.0), r.right_bottom() + Vec2::new(0.0, -2.0)], egui::Stroke::new(2.5_f32, ACCENT));
                        }
                        if resp.clicked() || ctx.input(|i| i.key_pressed(match v { View::Scan => egui::Key::F1, View::Review => egui::Key::F2, View::Editor => egui::Key::F3 })) && enabled {
                            if v == View::Editor && self.editor.is_none() {
                                if let Some(&id) = self.selection().first() {
                                    self.open_editor(id);
                                }
                            } else {
                                self.view = v;
                            }
                        }
                        ui.add_space(S3);
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let total: usize = self.project.documents.iter().map(|d| d.pages.len()).sum();
                        if primary(ui, "Esporta…").on_hover_text("Ctrl+S").clicked() {
                            self.open_export();
                        }
                        ui.add_space(S2);
                        let busy = self.pending() + self.shared.rendering.load(Ordering::SeqCst);
                        if busy > 0 {
                            let (rect, _) = ui.allocate_exact_size(Vec2::splat(18.0), egui::Sense::hover());
                            spinner(ui.painter(), rect.center(), 7.0, ui.input(|i| i.time));
                            ui.label(RichText::new(format!("{busy} in elaborazione")).color(MUTED));
                            ui.ctx().request_repaint_after(Duration::from_millis(33));
                        } else {
                            let n = self.project.documents.len();
                            ui.label(RichText::new(format!("{n} {} · {total} {}", if n == 1 { "documento" } else { "documenti" }, if total == 1 { "pagina" } else { "pagine" })).color(MUTED));
                        }
                    });
                });
            });
    }

    fn export_dialog(&mut self, ctx: &egui::Context) {
        let Some(dlg) = &mut self.export else { return };
        // Velo sopra l'app: blocca i clic dietro la finestra.
        let screen = ctx.screen_rect();
        egui::Area::new(egui::Id::new("scrim")).order(egui::Order::PanelResizeLine).fixed_pos(screen.min).show(ctx, |ui| {
            ui.painter().rect_filled(screen, 0.0, Color32::from_black_alpha(150));
            ui.allocate_rect(screen, egui::Sense::click());
        });
        let mut open = true;
        let mut go = false;
        let mut close = false;
        egui::Window::new(RichText::new("Esporta").size(18.0).strong())
            .collapsible(false)
            .resizable(false)
            .fixed_size([440.0, 0.0])
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(egui::Frame::window(&ctx.style()).inner_margin(egui::Margin::same(S5)))
            .open(&mut open)
            .show(ctx, |ui| {
                ui.set_width(440.0);
                ui.label(RichText::new("Un file per documento.").color(MUTED));
                section(ui, "Formato");
                segmented(ui, &mut dlg.format, &[(ExportFormat::Pdf, "PDF"), (ExportFormat::Jpeg, "JPEG"), (ExportFormat::Tiff, "TIFF")], 440.0);
                ui.add_space(S1);
                let hint = match dlg.format {
                    ExportFormat::Pdf => "PDF con le immagini originali, ricercabile se l'OCR è attivo.",
                    ExportFormat::Jpeg => "Una cartella per documento, un JPEG per pagina.",
                    ExportFormat::Tiff => "TIFF multipagina, compressione JPEG.",
                };
                ui.label(RichText::new(hint).small().color(MUTED));
                section(ui, "Testo");
                ui.add_enabled_ui(self.ocr_available && dlg.format == ExportFormat::Pdf, |ui| {
                    toggle(ui, &mut dlg.ocr, "OCR (testo ricercabile)");
                });
                if !self.ocr_available {
                    ui.label(RichText::new("Tesseract non trovato: OCR non disponibile.").small().color(WARN));
                }
                section(ui, "Cartella");
                ui.add(egui::TextEdit::singleline(&mut dlg.folder).desired_width(f32::INFINITY));
                section(ui, "Documenti");
                egui::ScrollArea::vertical().max_height(180.0).show(ui, |ui| {
                    for d in &self.project.documents {
                        let mut on = dlg.docs.contains(&d.id);
                        let label = format!("{}  ·  {} pag.", d.name, d.pages.len());
                        if ui.add_enabled(!d.pages.is_empty(), egui::Checkbox::new(&mut on, label)).changed() {
                            if on {
                                dlg.docs.insert(d.id);
                            } else {
                                dlg.docs.remove(&d.id);
                            }
                        }
                    }
                });
                if !dlg.results.is_empty() {
                    ui.add_space(S2);
                    for r in &dlg.results {
                        match r {
                            Ok(p) => ui.label(RichText::new(format!("✓ {}", p.display())).small().color(OK)),
                            Err(e) => ui.label(RichText::new(format!("✗ {e}")).small().color(ERR)),
                        };
                    }
                }
                let stopping = dlg.cancel.load(Ordering::Relaxed);
                if dlg.running && dlg.ocr_total > 0 && dlg.writing.is_none() {
                    ui.add_space(S3);
                    ui.add(egui::ProgressBar::new(dlg.ocr_done as f32 / dlg.ocr_total as f32).fill(ACCENT));
                    ui.add_space(S1);
                    let eta = eta_label(dlg.started.elapsed(), dlg.ocr_done, dlg.ocr_total);
                    ui.label(RichText::new(format!("OCR: {} di {} pagine  ·  {eta}", dlg.ocr_done, dlg.ocr_total)).color(MUTED));
                }
                ui.add_space(S4);
                ui.horizontal(|ui| {
                    if dlg.running {
                        let (rect, _) = ui.allocate_exact_size(Vec2::splat(20.0), egui::Sense::hover());
                        spinner(ui.painter(), rect.center(), 8.0, ui.input(|i| i.time));
                        let label = match dlg.writing {
                            _ if stopping => "Interruzione: finisco le pagine in corso…".to_string(),
                            Some((d, n)) if n > 1 => format!("Scrittura del documento {d} di {n}…"),
                            Some(_) => "Scrittura del file…".to_string(),
                            None if dlg.ocr_total > 0 => "Riconoscimento del testo…".to_string(),
                            None => "Esportazione…".to_string(),
                        };
                        ui.label(RichText::new(label).color(MUTED));
                        ui.ctx().request_repaint_after(Duration::from_millis(33));
                    } else if !dlg.results.is_empty() && button(ui, "Apri cartella").clicked() {
                        let _ = std::process::Command::new("explorer").arg(&dlg.folder).spawn();
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let n = dlg.docs.len();
                        let label = if n == 1 { "Esporta 1 documento".to_string() } else { format!("Esporta {n} documenti") };
                        if !dlg.running && ui.add_enabled(n > 0, egui::Button::new(RichText::new(label).color(ON_ACCENT).strong()).fill(ACCENT).min_size(Vec2::new(0.0, 34.0))).clicked() {
                            go = true;
                        }
                        let label = if dlg.running { "Interrompi" } else if dlg.results.is_empty() { "Annulla" } else { "Chiudi" };
                        if ui.add_enabled(!stopping || !dlg.running, egui::Button::new(label)).clicked() {
                            close = true;
                        }
                    });
                });
            });
        if go {
            self.start_export();
        }
        if close || !open {
            // Durante il lavoro la finestra resta: si chiede solo di fermarsi.
            match &self.export {
                Some(d) if d.running => d.cancel.store(true, Ordering::Relaxed),
                _ => self.export = None,
            }
        }
    }

    fn toast_ui(&mut self, ctx: &egui::Context) {
        let Some((text, color, at)) = &self.toast else { return };
        let age = at.elapsed().as_secs_f32();
        if age > 3.5 {
            self.toast = None;
            return;
        }
        let alpha = ((3.5 - age) / 0.4).clamp(0.0, 1.0);
        let screen = ctx.screen_rect();
        let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Tooltip, egui::Id::new("toast")));
        let pos = egui::pos2(screen.center().x, screen.bottom() - 40.0);
        let galley = painter.layout_no_wrap(text.clone(), egui::FontId::proportional(14.0), color.gamma_multiply(alpha));
        let rect = egui::Rect::from_center_size(pos, galley.size() + Vec2::new(32.0, 18.0));
        painter.rect(rect, 10.0, CARD_HI.gamma_multiply(alpha), egui::Stroke::new(1.0_f32, LINE.gamma_multiply(alpha)));
        painter.galley(rect.center() - galley.size() / 2.0, galley, *color);
        ctx.request_repaint_after(Duration::from_millis(50));
    }

    fn screenshot(&mut self, ctx: &egui::Context) {
        let pending = self.pending() + self.shared.rendering.load(Ordering::SeqCst) + self.requested.len();
        let Some(shot) = &mut self.shot else { return };
        shot.frames += 1;
        ctx.request_repaint();
        if shot.shoot && !shot.shot_fired && self.live.is_some() && shot.started.elapsed() > Duration::from_secs(3) {
            shot.shot_fired = true;
            self.shared.ctl.lock().unwrap().shoot = true;
            return;
        }
        if shot.export && pending == 0 && self.export.is_none() && shot.frames > 5 {
            shot.export = false;
            shot.frames = 0;
            self.open_export();
            return;
        }
        let waited = shot.started.elapsed();
        let ready = shot.frames > 30 && pending == 0 && waited > Duration::from_millis(if self.demo { 1500 } else { 6000 });
        if ready || waited > Duration::from_secs(40) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot);
        }
        let image = ctx.input(|i| i.events.iter().find_map(|e| match e {
            egui::Event::Screenshot { image, .. } => Some(image.clone()),
            _ => None,
        }));
        if let Some(image) = image {
            let (w, h) = (image.size[0] as u32, image.size[1] as u32);
            let data: Vec<u8> = image.pixels.iter().flat_map(|p| [p.r(), p.g(), p.b(), p.a()]).collect();
            if let Some(buf) = image::RgbaImage::from_raw(w, h, data) {
                let _ = buf.save(&shot.path);
            }
            let _ = self.project.save();
            self.ctl().shutdown = true;
            std::thread::sleep(Duration::from_millis(300));
            std::process::exit(0);
        }
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.drain(ctx);
        self.shortcuts(ctx);
        // In editor senza pagina (eliminata o annullata) si torna alla revisione.
        if self.view == View::Editor && self.editor.as_ref().map_or(true, |e| self.project.page(e.page).is_none()) {
            let first = self.selection().first().copied().or_else(|| self.project.documents.iter().flat_map(|d| &d.pages).next().map(|p| p.id));
            match (self.editor.is_none(), first) {
                (true, Some(id)) => self.open_editor(id),
                // Pagine in arrivo: l'editor si apre appena ce n'è una.
                (true, None) if self.pending() > 0 => {}
                _ => {
                    self.editor = None;
                    self.view = View::Review;
                }
            }
        }
        let active = self.view == View::Scan && self.export.is_none();
        if self.ctl().active != active {
            self.ctl().active = active;
        }
        self.top_bar(ctx);
        match self.view {
            View::Scan => scan::show(self, ctx),
            View::Review => review::show(self, ctx),
            View::Editor => editor::show(self, ctx),
        }
        self.export_dialog(ctx);
        self.toast_ui(ctx);
        if self.dirty && self.last_save.elapsed() > Duration::from_millis(500) {
            if let Err(e) = self.project.save() {
                self.toast(format!("Progetto non salvato: {e:#}"), ERR);
            }
            self.dirty = false;
            self.last_save = Instant::now();
        }
        self.screenshot(ctx);
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        let _ = self.project.save();
        self.project.collect_garbage();
        self.ctl().shutdown = true;
    }
}

pub fn to_color(img: &Rgb) -> ColorImage {
    ColorImage::from_rgb([img.w, img.h], &img.data)
}

fn default_export_dir() -> PathBuf {
    std::env::var_os("USERPROFILE")
        .map(|h| PathBuf::from(h).join("Documents").join("scannio"))
        .unwrap_or_else(|| PathBuf::from("scansioni"))
}

// ---------------------------------------------------------------------------
// Demo: pagine di esempio dalla cartella del progetto, nessuna camera
// ---------------------------------------------------------------------------

fn demo_load(path: &str) -> Option<Rgb> {
    let img = image::open(path).ok()?.to_rgb8();
    Some(Rgb::from_vec(img.width() as usize, img.height() as usize, img.into_raw()))
}

fn demo_feed(shared: &Arc<Shared>, tx: &Sender<Msg>, jobs: &Sender<Job>, project: &mut Project, ctx: &egui::Context) {
    let sheets = project.documents[0].id;
    project.doc_mut(sheets).unwrap().name = "Lettere".into();
    let book = project.new_document("Libro");
    let list = [
        ("demo/input.jpg", Mode::Sheets, sheets),
        ("samples/iriscan_page_1.png", Mode::Sheets, sheets),
        ("demo/book_spread.jpg", Mode::Book, book),
    ];
    shared.pending.fetch_add(list.len(), Ordering::SeqCst);
    let (s, t, j, c) = (shared.clone(), tx.clone(), jobs.clone(), ctx.clone());
    std::thread::spawn(move || {
        // Anteprima fissa con il riquadro rilevato.
        if let Some(frame) = demo_load("demo/book_spread.jpg") {
            let (small, _) = scannio_core::image::downscale_to(&scannio_core::image::Gray::from_rgb(&frame), 640);
            let spread = scannio_vision::detect_spread_detailed(&small, &Default::default());
            let quad = spread.as_ref().map(|s| s.quad).or_else(|| scannio_vision::detect::detect_spread(&small, &Default::default()).map(|d| d.quad));
            let gutter = if spread.is_none() { quad.as_ref().and_then(|q| workers::gutter_line(&small, q)).map(|(g, _)| g) } else { None };
            let _ = t.send(Msg::Live { image: small.to_rgb(), quad, spread, gutter, guide: Guide::Holding(0.65), fps: 8.0 });
            c.request_repaint();
        }
        for (path, mode, doc) in list {
            match demo_load(path) {
                Some(frame) => {
                    let _ = j.send(Job { frame, original: None, mode, doc, replace: None, effect: Effect::Color });
                }
                None => {
                    s.pending.fetch_sub(1, Ordering::SeqCst);
                }
            }
        }
    });
}

fn demo_shoot(app: &mut App) {
    let (doc, replace, mode) = {
        let mut c = app.ctl();
        (c.doc, c.retake.take(), c.mode)
    };
    let jobs = app.jobs.clone();
    let shared = app.shared.clone();
    shared.pending.fetch_add(1, Ordering::SeqCst);
    let effect = app.effect;
    std::thread::spawn(move || match demo_load(if mode == Mode::Book { "demo/book_spread.jpg" } else { "demo/input.jpg" }) {
        Some(frame) => {
            let _ = jobs.send(Job { frame, original: None, mode, doc, replace, effect });
        }
        None => {
            shared.pending.fetch_sub(1, Ordering::SeqCst);
        }
    });
}

// ---------------------------------------------------------------------------

#[derive(Default)]
struct Args {
    demo: bool,
    project: PathBuf,
    screenshot: Option<PathBuf>,
    view: Option<String>,
    loupe: bool,
    shoot: bool,
    mode: Option<String>,
}

fn parse_args() -> Args {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let value = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let demo = args.iter().any(|a| a == "--demo");
    let project = value("--project").map(PathBuf::from).unwrap_or_else(|| {
        if demo {
            std::env::temp_dir().join("scannio-demo")
        } else {
            std::env::current_dir().unwrap_or_default().join("scansioni").join("progetto")
        }
    });
    Args {
        demo,
        project,
        screenshot: value("--screenshot").map(PathBuf::from),
        view: value("--view"),
        loupe: args.iter().any(|a| a == "--loupe"),
        shoot: args.iter().any(|a| a == "--shoot"),
        mode: value("--mode"),
    }
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let args = parse_args();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1360.0, 880.0]).with_min_inner_size([980.0, 640.0]).with_title("scannio"),
        ..Default::default()
    };
    eframe::run_native("scannio", options, Box::new(move |cc| Ok(Box::new(App::new(cc, &args).map_err(|e| e.to_string())?))))
        .map_err(|e| anyhow!(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eta_follows_the_pace() {
        let s = Duration::from_secs;
        assert_eq!(eta_label(s(5), 1, 100), "stima del tempo…");
        // 10 pagine in 20 s, ne restano 90: 180 s.
        assert_eq!(eta_label(s(20), 10, 100), "circa 3 min");
        assert_eq!(eta_label(s(20), 98, 100), "meno di un minuto");
    }
}
