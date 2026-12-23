//! Orchestrazione di una scansione completa.
//!
//! Unisce i pezzi che CLI e GUI devono condividere:
//! orientamento assistito dall'OCR → pipeline di visione → normalizzazione al
//! formato carta → codifica JPEG (una sola volta) → OCR del testo → PDF con
//! livello testo, saltando le pagine duplicate.

pub mod project;

use std::path::Path;

use anyhow::Result;
use scannio_core::image::{downscale_to, rotate90_gray, rotate90_rgb, Gray, Rgb};
use scannio_core::types::{Effect, PageAnalysis, ProcessParams};
use scannio_export::{write_pdf_jpeg, JpegPage, PdfOptions, TextWord};
use scannio_ocr::{OcrConfig, OcrResult};
use scannio_vision::{quality, PageResult};

/// Parametri di una sessione di scansione.
#[derive(Clone, Debug)]
pub struct ScanOptions {
    pub effect: Effect,
    pub dpi: f32,
    /// OCR attivo (livello testo nel PDF e file .txt).
    pub ocr: bool,
    pub ocr_config: OcrConfig,
    /// Formato carta forzato, es. "A4"; `None` = dimensioni del contenuto.
    pub page_format: Option<String>,
    /// Orienta la pagina usando l'OCR (se disponibile) prima della pipeline.
    pub smart_rotate: bool,
    /// Scarta le pagine identiche alla precedente.
    pub skip_duplicates: bool,
    /// Immagine del piano vuoto: se presente, il foglio si trova per
    /// sottrazione dello sfondo (molto più preciso e stabile).
    pub background: Option<Gray>,
    pub jpeg_quality: u8,
    /// Libro aperto: ogni fotogramma è uno spread da dividere in due pagine.
    pub book: bool,
}

impl Default for ScanOptions {
    fn default() -> Self {
        Self {
            effect: Effect::Color,
            dpi: 300.0,
            ocr: false,
            ocr_config: OcrConfig::default(),
            page_format: None,
            smart_rotate: true,
            skip_duplicates: false,
            background: None,
            jpeg_quality: 92,
            book: false,
        }
    }
}

/// Pagina acquisita ed elaborata.
#[derive(Clone)]
pub struct ScannedPage {
    pub image: Rgb,
    /// JPEG codificato una sola volta: usato per il file e per il PDF.
    pub jpeg: Vec<u8>,
    pub text_words: Vec<TextWord>,
    pub text: String,
    pub analysis: PageAnalysis,
    pub hash: u64,
    pub rotate_quarters: u8,
}

impl ScannedPage {
    pub fn pdf_page(&self, dpi: f32) -> JpegPage {
        JpegPage {
            jpeg: self.jpeg.clone(),
            width: self.image.w,
            height: self.image.h,
            dpi,
            text: self.text_words.clone(),
        }
    }
}

/// Motore di scansione con stato (per il rilevamento dei duplicati).
pub struct Scanner {
    pub options: ScanOptions,
    hashes: Vec<u64>,
    /// Verso del libro sul piano (0 o 2 quarti di giro).
    book_turn: u8,
    /// Scatti di libro prima del prossimo controllo OCR del verso.
    book_recheck: u32,
}

/// Ogni quanti scatti si ricontrolla il verso del libro.
const BOOK_RECHECK: u32 = 8;
/// Sotto questo punteggio (circa 5 parole) l'OCR ha letto solo rumore.
const MIN_OCR_SCORE: f32 = 3000.0;

impl Scanner {
    pub fn new(options: ScanOptions) -> Self {
        Self {
            options,
            hashes: Vec::new(),
            book_turn: 0,
            book_recheck: 0,
        }
    }

    pub fn ocr_available(&self) -> bool {
        scannio_ocr::is_available(&self.options.ocr_config)
    }

    /// Elabora un fotogramma. `Ok(None)` se la pagina è un duplicato.
    pub fn scan(&mut self, frame: &Rgb) -> Result<Option<ScannedPage>> {
        let result =
            scannio_vision::process_page_with_quad(frame, &self.params(), self.known_quad(frame));
        Ok(self.orient_and_finish(vec![result])?.pop())
    }

    /// Pagine di un fotogramma secondo la modalità: una (foglio) o due (libro).
    pub fn scan_frame(&mut self, frame: &Rgb) -> Result<Vec<ScannedPage>> {
        if self.options.book {
            self.scan_book(frame)
        } else {
            Ok(self.scan(frame)?.into_iter().collect())
        }
    }

    /// Libro aperto: le due pagine dello spread, sinistra poi destra (una
    /// sola se l'inquadratura non è uno spread). I duplicati sono omessi.
    pub fn scan_book(&mut self, frame: &Rgb) -> Result<Vec<ScannedPage>> {
        // Lo spread si ruota prima di trovare la piega: pagine già nell'ordine giusto.
        let params = ProcessParams { force_quarters: self.options.smart_rotate.then_some(self.book_turn), ..self.params() };
        let results = scannio_vision::process_spread(frame, &params, self.known_quad(frame));
        self.orient_and_finish(results)
    }

    /// Con lo sfondo calibrato il quadrilatero si ricava per differenza:
    /// nessuna euristica sul colore, nessun ritaglio che cambia tra frame.
    fn known_quad(&self, frame: &Rgb) -> Option<scannio_core::geom::Quad> {
        let bg = self.options.background.as_ref()?;
        let d = scannio_vision::detect_with_background(&Gray::from_rgb(frame), bg)?;
        log::debug!("sfondo: conf={:.2} area={:.3}", d.confidence, d.area_frac(frame.w, frame.h));
        Some(d.quad)
    }

    /// L'orientamento si decide sulla pagina già rettificata (niente
    /// scrivania nel campo): prima la geometria, l'OCR solo se serve.
    fn params(&self) -> ProcessParams {
        ProcessParams {
            auto_rotate: self.options.smart_rotate,
            effect: self.options.effect,
            dpi: self.options.dpi,
            page_size: self.options.page_format.clone(),
            ..Default::default()
        }
    }

    /// OCR della pagina finale (ridotta a 2400 px): coordinate già corrette.
    fn ocr_page(&self, image: &Rgb) -> Option<(OcrResult, f32)> {
        let (small, scale) = downscale_to(&Gray::from_rgb(image), 2400);
        match scannio_ocr::recognize(&small.to_rgb(), &self.options.ocr_config) {
            Ok(r) => Some((r, scale)),
            Err(e) => {
                log::warn!("OCR non riuscito: {e:#}");
                None
            }
        }
    }

    /// La pagina è capovolta? `None` se il testo non basta per dirlo. Legge
    /// la fascia centrale (un terzo del tempo: 0 errori su 354 pagine) e tutta
    /// la pagina solo se la fascia è vuota.
    fn upside_down(&self, page: &Gray) -> Option<bool> {
        let quick = |g: &Gray| {
            scannio_ocr::recognize(&g.to_rgb(), &self.options.ocr_config)
                .map(|r| ocr_score(&r))
                .unwrap_or(0.0)
        };
        let band = page.crop(0, (page.h as f32 * 0.35) as i32, page.w as i32, (page.h as f32 * 0.3) as i32);
        for g in [&band, page] {
            let flipped = rotate90_gray(g, 2);
            let (here, there) = std::thread::scope(|s| {
                let f = s.spawn(|| quick(&flipped));
                (quick(g), f.join().unwrap_or(0.0))
            });
            if here.max(there) >= MIN_OCR_SCORE {
                if there > here * 1.3 {
                    return Some(true);
                }
                if here > there * 1.3 {
                    return Some(false);
                }
            }
        }
        None
    }

    /// Verso (0°/180°), formato carta, hash, JPEG e OCR delle pagine di un
    /// fotogramma. Le pagine di uno spread condividono l'orientamento: se lo
    /// spread è capovolto si ruotano entrambe e si scambia l'ordine.
    fn orient_and_finish(&mut self, mut results: Vec<PageResult>) -> Result<Vec<ScannedPage>> {
        let ocr_on = self.options.ocr && self.ocr_available();
        // Il verso lo decide il testo riconosciuto. Un libro sul piano non si
        // gira da solo: deciso una volta, si ricontrolla solo ogni tanto.
        let book = self.options.book;
        let due = !book || self.book_recheck == 0;
        if !due {
            self.book_recheck -= 1;
        } else if self.options.smart_rotate && self.ocr_available() {
            let inky = results
                .iter()
                .max_by(|a, b| a.analysis.ink_ratio.total_cmp(&b.analysis.ink_ratio))
                .expect("almeno una pagina");
            let flip = self.upside_down(&inky.preview);
            if flip.is_some() && book {
                self.book_recheck = BOOK_RECHECK;
            }
            if flip == Some(true) {
                log::debug!("orientamento corretto dall'OCR: +180°");
                if book {
                    self.book_turn = (self.book_turn + 2) % 4;
                }
                for r in results.iter_mut() {
                    r.image = rotate90_rgb(&r.image, 2);
                    r.preview = rotate90_gray(&r.preview, 2);
                    r.analysis.rotate_quarters = (r.analysis.rotate_quarters + 2) % 4;
                }
                results.reverse();
                for (i, r) in results.iter_mut().enumerate() {
                    if r.analysis.book_page != 0 {
                        r.analysis.book_page = i as u8 + 1;
                    }
                }
            }
        }

        // Formato carta standard, se richiesto.
        if let Some(fmt) = self
            .options
            .page_format
            .as_ref()
            .and_then(|n| quality::FORMATS.iter().find(|f| f.name.eq_ignore_ascii_case(n)))
        {
            for r in results.iter_mut() {
                r.image = scannio_vision::pipeline::normalize_page_size(&r.image, self.options.dpi, fmt);
            }
        }

        // OCR delle pagine in parallelo (processi separati).
        let ocrs: Vec<Option<(OcrResult, f32)>> = if ocr_on {
            std::thread::scope(|s| {
                let hs: Vec<_> = results.iter().map(|r| s.spawn(|| self.ocr_page(&r.image))).collect();
                hs.into_iter().map(|h| h.join().ok().flatten()).collect()
            })
        } else {
            results.iter().map(|_| None).collect()
        };

        let mut out = Vec::new();
        for (result, ocr) in results.into_iter().zip(ocrs) {
            // Duplicati sull'hash percettivo: confronta solo con l'ultimo scatto
            // (al massimo le ultime 2 pagine) e soglia stretta (<= 2), così due
            // pagine di testo diverse dello stesso libro non vengono mai scartate.
            let hash = quality::phash(&result.preview);
            if self.options.skip_duplicates
                && self.hashes.iter().rev().take(2).any(|h| quality::hamming(*h, hash) <= 2)
            {
                continue;
            }
            self.hashes.push(hash);
            // Codifica JPEG una sola volta.
            let jpeg = scannio_export::encode_jpeg(&result.image, self.options.jpeg_quality)?;
            let (text_words, text) = match ocr {
                Some((r, scale)) => (to_text_words_scaled(&r, self.options.dpi, scale), r.text),
                None => (Vec::new(), String::new()),
            };
            out.push(ScannedPage {
                rotate_quarters: result.analysis.rotate_quarters,
                image: result.image,
                jpeg,
                text_words,
                text,
                analysis: result.analysis,
                hash,
            });
        }
        Ok(out)
    }

    /// Scrive il PDF con livello testo, senza ricodificare le immagini.
    pub fn write_pdf(&self, pages: &[ScannedPage], path: &Path, title: &str) -> Result<()> {
        let jpeg_pages: Vec<JpegPage> = pages.iter().map(|p| p.pdf_page(self.options.dpi)).collect();
        let opts = PdfOptions {
            title: title.to_string(),
            ..Default::default()
        };
        write_pdf_jpeg(path, &jpeg_pages, &opts)
    }
}

/// Quanto testo credibile ha riconosciuto l'OCR.
fn ocr_score(r: &OcrResult) -> f32 {
    r.words
        .iter()
        .map(|w| w.confidence * (w.text.chars().count() as f32 + 1.0))
        .sum()
}

fn to_text_words_scaled(result: &OcrResult, dpi: f32, extra: f32) -> Vec<TextWord> {
    let scale = 72.0 / dpi.max(1.0) / extra.max(1e-6);
    result
        .words
        .iter()
        .map(|w| TextWord {
            text: w.text.clone(),
            x: w.x * scale,
            y: w.y * scale,
            size: (w.height * scale).clamp(4.0, 72.0),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use scannio_core::geom::{H, P};

    pub(crate) fn photo() -> Rgb {
        let mut page = Gray::new(600, 800, 245);
        for line in 0..28 {
            let y = 60 + line * 25;
            for yy in y..y + 9 {
                for x in 50..(50 + 400) {
                    page.set(x, yy, 30);
                }
            }
        }
        let quad = scannio_core::geom::Quad::new(
            P::new(150.0, 50.0),
            P::new(650.0, 80.0),
            P::new(640.0, 560.0),
            P::new(120.0, 530.0),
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
        scannio_core::image::warp_gray(&page, &h, 800, 600, scannio_core::image::Fill::Value(30))
            .to_rgb()
    }

    #[test]
    fn scans_and_skips_duplicates() {
        let frame = photo();
        let mut scanner = Scanner::new(ScanOptions {
            smart_rotate: false,
            skip_duplicates: true,
            ..Default::default()
        });
        let first = scanner.scan(&frame).unwrap();
        assert!(first.is_some(), "prima pagina non prodotta");
        let first = first.unwrap();
        assert!(!first.jpeg.is_empty());
        assert!(first.image.w > 200);
        // La stessa immagine due volte è un duplicato.
        assert!(scanner.scan(&frame).unwrap().is_none());
    }

    #[test]
    fn writes_pdf_from_jpeg() {
        let frame = photo();
        let mut scanner = Scanner::new(ScanOptions {
            smart_rotate: false,
            ..Default::default()
        });
        let page = scanner.scan(&frame).unwrap().unwrap();
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("scan-test.pdf");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        scanner.write_pdf(&[page], &path, "test").unwrap();
        let data = std::fs::read(&path).unwrap();
        assert!(data.starts_with(b"%PDF-1.7"));
        assert!(data.len() > 2000);
        let _ = std::fs::remove_file(&path);
    }
}
