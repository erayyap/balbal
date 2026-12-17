# Changelog

## 0.9.0

- Add optional CUDA inference for v2, Manas and Miskal. Reduce copies in CTC preparation and skip redundant Miskal beam lookups.

## 0.8.0

- Stream miskal-en and miskal-en-lm in segment mode from Python, `balbal live` or the WebSocket API.

## 0.7.2

- miskal-en and miskal-en-lm are many times faster on Apple Silicon: the miskal engine (0.2.1) has NEON kernels for 64-bit ARM (it ran
  portable code before). The text is unchanged.

## 0.7.1

- miskal-en and miskal-en-lm download from the public repository freyavoice/miskal-en (0.7.0 pointed at one that needs a login).

## 0.7.0

- miskal-en and miskal-en-lm: tiny English speech recognition models (5.9 MB, and 7.7 MB with their language model; Apache 2.0) on the
  miskal Rust engine, through the same API: `balbal run --model miskal-en speech.wav`, `balbal.load('miskal-en-lm')`, `balbal serve
  --model miskal-en`. Mean WER over seven English test sets: 11.34 % (miskal-en), 10.67 % (miskal-en-lm). The wheel carries the engine
  (`balbal/_native/liblct_engine_{v2,v3}`, picked per CPU like the operator library; macOS arm64: portable kernels, slower) and decodes
  with the settings behind the reported scores; on 16 kHz clips up to 40 s the text is the same as the engine's own CLI.
- The miskal models are offline only: lowercase words, numbers as words, no punctuation, no per-word timestamps (`--format srt / vtt`
  and `balbal live` refuse them), no hotwords or domain LM. Audio longer than 40 s is cut at its quietest 100 ms between 25 and 40 s of
  each piece; input below -65 dBFS RMS is silence (empty text).
- miskal engine 0.2.0: the C API gains `lct_load_json` (external language model, the tr / en decoding presets and their overrides),
  `lct_last_error` and `lct_version`.

## 0.6.15

- Turkish ITN reads numbers spoken in pieces with commas as one number: in a comma-separated chain of number runs a lone bir / on / yüz /
  altı / bin is a number too ('altı, bir, dokuz, sekiz' -> '6, 1, 9, 8', was 'altı, bir, 9, 8'; 'on iki, on, bin dokuz yüz seksen beş' ->
  '12, 10, 1985'), and a piece of 2-4 digits read one by one is one group ('sıfır beş beş dokuz, üç dört üç' -> '0559, 343', 'artı dokuz
  sıfır, beş üç iki' -> '+90, 532'). A chain with no other number stays as it is ('bir, bir şey').
- 'çift' followed by a comma still doubles the next digit ('çift, sıfır beş' -> '005').
- Zeros before the last single digit of a number are one group: 'sıfır sıfır dört' -> '004' (was '0 04'), 'çift sıfır yedi' -> '007' (was
  '00 7'). Digit-by-digit dictation stays as it was. Model outputs are unchanged.

## 0.6.14

- Turkish ITN writes phone numbers with a country code: 'artı' right before a phone-like number is '+', and after 'artı' or 'ülke kodu',
  'doksan <digit> yüz ...' is Turkey's 90 and a 3-digit operator or area code: 'ülke kodu artı doksan beş yüz on beş sıfır otuz sıfır bir
  otuz altı' -> 'ülke kodu +90 515 030 01 36' (was 'artı 95 115 030 01 36'). 'iki artı iki', 'artı KDV' and 'artı iki tane daha' keep
  'artı'. Model outputs are unchanged.

## 0.6.13

- Turkish ITN writes 'çift' + a digit as that digit twice: 'çift sıfır' -> '00' ('555 0 20 çift 0 92' -> '555 020 00 92'),
  'çift beş üç' -> '55 3'. 'çift' with no digit after it ('çift kişilik') stays a word.
- Zeros in digit sequences (phone, account, ID numbers): a lone 0 joins the 2-3 digit group after it ('0 532 123 45 67' -> '0532 123 45 67',
  '555 0 20' -> '555 020'), and '0 <digit>' pairs join when they end the number or a longer group follows ('15 0 9 99' -> '15 09 99',
  '22 0 0' -> '22 00'). Digit-by-digit dictation ('8 0 3 0 0 3 3') and a 0 before a year ('0 2005') stay as they were. Model outputs are
  unchanged.

## 0.6.12

- Turkish ITN writes engine sizes as decimals: 'Golf bir beş TSI' -> 'Golf 1.5 TSI' (was '1 5'), 'Taigo bir sıfır mı bir beş mi' -> 'Taigo 1.0
  mı 1.5 mi', 'bir nokta beş' / 'sıfır virgül beş' -> '1.5' / '0,5'. A digit pair becomes a decimal only next to an engine word (TSI, TDI,
  motor, benzinli, dizel, hibrit, litre ...) or, for the usual sizes (1.0, 1.2-1.6, 1.8, 2.0, 2.5, 3.0) after a car model name; other spoken digit
  pairs stay as they were ('bir beş dakika' -> '1 5 dakika').
- 'buçuk' / 'yarım' before 'milyon' / 'milyar': 'bir buçuk milyon lira' -> '1,5 milyon lira' (was 'bir buçuk 1000000 lira'), 'yarım milyon' stays
  words (was 'yarım 1000000'). A lone 'milyon' is never written as 1000000.
- Dates: a zero and the digit after it join when the run ends in a year ('sıfır beş sıfır yedi bin dokuz yüz doksan beş' -> '05 07 1995',
  was '0 5 0 7 1995'); month 'on' before a year is kept ('yirmi üç on iki bin altı' -> '23 10 2006', was '23 12006'); 'sıfır iki bin beş'
  -> '0 2005' (was '0 2 1005'; the zero-digit split now applies only before a 19xx / 18xx year). Model outputs are unchanged.

## 0.6.11

- No functional change from 0.6.10: comment update in `itn.py` only.

## 0.6.10

- Turkish ITN: a lone 'on' / 'yüz' / 'bin' that is the whole transcript stays a word again ('On.' -> 'On.', as in 0.6.3; 0.6.4-0.6.9 wrote '10.').
  Before a unit it is still written with digits ('on gün' -> '10 gün', 'bin lira' -> '1000 lira'), and inside a spoken e-mail address it is
  still a digit. Model outputs are unchanged.

## 0.6.9

- Turkish ITN writes Volkswagen model and engine names as the maker does: 'ay di 7' -> 'ID.7' ("ay di üçe" -> "ID.3'e"), 'TSİ' / 'GTİ' /
  'TDİ' -> 'TSI' / 'GTI' / 'TDI', spelled 'E T S İ' -> 'eTSI', 'bir buçuk' / 'iki buçuk' before an engine name -> '1.5' / '2.5'. 'ay' and
  'di' elsewhere stay words. On a held-out call-transcript set 12 clips get better and 1 gets worse; model outputs are unchanged.

## 0.6.8

- Turkish ITN writes the apostrophe of a proper noun with a case suffix: 'ahmetle' -> "Ahmet'le", 'nihatın' -> "Nihat'ın", 'ankarada' ->
  "Ankara'da", 'antalyaya' -> "Antalya'ya". The names (Turkish given names and surnames from Wikidata, places, car models, companies) are listed
  in `balbal/itn_names.py` and only kept where neither the name nor its inflected forms are ordinary words, so 'peki', 'günler', 'site'
  stay. No dative after a person name ('Sabriye', 'Habibe' are names), no plural, and a listed name is never split ('Nurdan'). In cased text
  the name takes its written form; in all-lowercase text it stays lowercase ("nihat'ın"). On held-out Turkish call-transcript sets scored
  with a WER that splits words at apostrophes, per-clip WER drops 0.6-0.7 points; scoring that removes apostrophes (FLEURS, our own
  metrics) is unchanged, and model outputs are unchanged.

## 0.6.7

- Turkish ITN writes spoken e-mail addresses as addresses: 'burak nokta çelik at gmail nokta com' -> 'burak.celik@gmail.com',
  'mega alt tire ufuk bin dokuz yüz doksan beş at yandex nokta com' -> 'mega_ufuk1995@yandex.com', 'T R' / 'te re' -> 'tr', 'ko' -> 'co'.
  Spellings with the Turkish city alphabet ('Edirne Rize Denizli ...') become their letters, 'artı' becomes '+', and a word followed by its
  own letter-by-letter spelling is written once. It only fires on 'at' / 'et' followed by a domain that ends in a known suffix (com, net,
  org, edu, gov, tr, ...), so 'at' and 'et' as Turkish words stay. On 109 held-out call clips that dictate an address, WER on those clips
  goes from 21 % to 2 %; transcripts without an address are unchanged; model outputs are unchanged.

## 0.6.6

- Turkish ITN: decades and centuries with a plural suffix keep the whole number ('bin sekiz yüzlerden' -> "1800'lerden", was
  '1008 yüzlerden'; 'bin dokuz yüz seksenlerde' -> "1980'lerde", 'iki binlerin başında' -> "2000'lerin başında"). '-lerce' stays a word
  ('on binlerce kişi'). FLEURS Turkish test WER with ITN on: balbal-v2-manas 4.17 -> 4.08, balbal-v2 5.30 -> 5.23; call-transcript sets
  unchanged; model outputs are unchanged.

## 0.6.5

- Turkish ITN: a date read with digits no longer runs into the year ('sıfır altı sıfır dokuz bin dokuz yüz altmış üç' -> '0 6 0 9 1963',
  was '0 6 0 9963'; 'yirmi üç dokuz bin dokuz yüz seksen sekiz' -> '23 9 1988'). Amounts are unchanged ('kırk beş bin dokuz yüz' -> '45900').
- Turkish ITN joins acronyms: 2-3 spaced capitals ('T L' -> 'TL', 'E F T' -> 'EFT') and runs of letter names ('es em es' -> 'SMS',
  'de ne es' -> 'DNS', 'be de de ka' -> 'BDDK'). Codes and letter-by-letter spellings stay spaced ('E V 4 4', 'A R S L A N'), so do
  'A Ş' and ordinary words that are also letter names ('ne de olsa', 'ay be'). On Turkish call transcripts this lowers WER by 0.07-0.13
  points (per-clip, held-out call sets); model outputs are unchanged.

## 0.6.4

- Turkish ITN writes numbers the way call transcripts do (all Turkish models; on by default, `itn=False` turns it off):
  a single suffixed number word gets digits and an apostrophe ('saat ikide' -> "saat 2'de", 'beşten' -> "5'ten",
  'ayın onunda' -> "ayın 10'unda", 'yirmi dördüne' -> "24'üne"); a lone 'on' / 'yüz' / 'bin' before a unit ('on gün', 'bin lira') or
  as the whole text becomes digits; 'yüzde 20' -> '%20'; a half hour after a time word -> 'saat 8.30', "sabah 8.30'da".
  Pronoun and noun readings stay words ('onu', 'ona', 'biri', 'ikisi de', 'altında', 'yüzü'), and so do ordinals ('ikinci'),
  distributives ('beşer') and the idiom 'ikide bir'. On Turkish customer-call transcripts this lowers WER by 0.06-0.08 points
  (per-clip, two held-out call sets) with no change elsewhere; model outputs are unchanged.

## 0.6.3

- New model: **balbal-v2e-calliope** (`--model calliope`, `balbal.load('calliope')`), experimental Ancient Greek speech recognition
  (language `grc`, polytonic, lowercase, no punctuation) for classical (reconstructed or Erasmian) pronunciation. balbal-v2-manas
  architecture (40 ms frames) fine-tuned on 100% synthetic speech, 6-gram piece KenLM. One plain-operator graph (`onnx/model.onnx` +
  `model.onnx.data`, ~1.3 GB fp32); `--runtime fast` loads the same graph. balbal Community License 1.1.
  Hugging Face repo: [erayyapagci/balbal-v2e-calliope](https://huggingface.co/erayyapagci/balbal-v2e-calliope).
- balbal-v2, balbal-v2-manas and balbal-v2e-zellige are unchanged.

## 0.6.2

- `balbal.__version__` (and `balbal --version`, the server's `/health`) said 0.6.0 in the 0.6.1 package; it now matches the
  package version. No other change.

## 0.6.1

- The Moroccan Darija model is renamed **balbal-v2e-zellige** (the "e" stands for experimental); it was balbal-v2.1-zellige in 0.6.0.
  Hugging Face repo: [erayyapagci/balbal-v2e-zellige](https://huggingface.co/erayyapagci/balbal-v2e-zellige) (the old repo id
  redirects). `--model zellige`, `v2e` and `v2e-zellige` load it; the old names (`balbal-v2.1-zellige`, `v2.1`, `v2.1-zellige`, the old
  repo id) still work. Same weights and output. The model is downloaded once more into a new cache folder; the old folder
  `<HF_HOME>/balbal/balbal-v2.1-zellige` can be deleted. balbal-v2 and balbal-v2-manas are unchanged.

## 0.6.0

- New model: **balbal-v2.1-zellige** (`--model zellige`, `balbal.load('zellige')`), Moroccan Darija speech recognition (language `ary`, Arabic
  script, output as decoded: no casing, no number writing). Sabeq-ASR FastConformer encoder (80 ms output frames) with the balbal
  refiner and product-key memory, 6-gram piece KenLM. ONNX only: one plain-operator graph (`onnx/model.onnx`, ~1.2 GB fp32); `--runtime
  fast` loads the same graph without a warning. Offline transcription only: `balbal live` and the WebSocket stream
  raise a clear error for models with 80 ms frames (word timestamps are scaled to the frame length but not checked against forced alignment for this model).
- Licence: zellige is CC BY-NC-SA 4.0 (non-commercial), unlike balbal-v2 / balbal-v2-manas (balbal Community License 1.1). A model whose
  `model.json` declares a non-commercial `"license"` prints one notice naming it when first downloaded (a local folder: once per process);
  `balbal --help` lists each model with its language and licence.
- Model folders may set `"frame_samples"` (samples per output frame, default 640 = 40 ms) in `model.json`: long-audio windows, word times
  and the segment cuts follow it. balbal-v2 and balbal-v2-manas output is unchanged.

## 0.5.0

- Wheels for macOS (Apple Silicon, macOS 14+) and Windows x86-64, Python 3.11 and 3.12, with the native beam-search decoder and the
  custom onnxruntime operators compiled in (Windows: x86-64-v2, AVX2 and AVX-512 builds, chosen at run time as on Linux). macOS build
  support by Ali Kösekahya (#3). The Windows wheel also carries `kenlm.dll` (KenLM, LGPL), which flashlight-text's Windows KenLM
  module needs but its own wheel does not include.
- Windows fixes: model.json, decoder.json and the demo page are read as UTF-8; `balbal serve` decodes MP3 / M4A / video uploads
  through a closed temporary file; `balbal run` output redirected to a file or another program is written as UTF-8.
- Linux: the native code is unchanged from 0.4.0, and so is the output.

## 0.4.0

- Domain LM: `--domain-lm DIR` / `--domain-weight W` (`balbal run`, `live`, `serve`), `settings={'domain_lm': ..., 'domain_weight': ...}`
  or the same keys in a model folder's `decoder.json` mix a KenLM built on your own text (`training/build_lm.py --text`) into the
  general one: `p = (1 - w) p_general + w p_domain`, default weight 0.3. Without a domain LM the output is unchanged.
- `training/build_lm.py` (GitHub repository) builds an LM from `--text` alone.

## 0.3.1

- The README points to the models' new license, balbal Community License 1.1: small businesses may also build and sell speech
  products on balbal-v2 and balbal-v2-manas, with a visible "Powered by balbal" credit. No code changes; model files and output are
  unchanged from 0.3.0.

## 0.3.0

- Models trained on the balbal architectures, in any language, load by Hugging Face repo id or folder:
  `balbal.load('owner/name')`, `balbal run --model owner/name`, `balbal serve --model ./my-model`. They need `model.json`, `lm/`
  and `onnx/` (exported with `inference/export_onnx.py` from the GitHub repo); a `decoder.json` in the model replaces the default
  decoder settings.
- `model.json` may name the model's `languages` (primary first), its `itn` and `long_windows`. Number writing (ITN) and hotword casing
  follow the primary language: Turkish keeps its ITN, other languages keep numbers as the model writes them.
- The servers take model names, folders and repo ids; Wyoming routes a request's language to a served model with that language.
- Subtitles end segments at `؟ 。 ？ ！ ।` too; word timing treats `« » „ ¿ ¡ ، ؟ ؛ 。 、` as punctuation.
- The output of balbal-v2 and balbal-v2-manas is unchanged from 0.2.0 (text, timings, confidence).

## 0.2.0

- Live transcription: `model.stream()` / `model.transcribe_stream()` give partial and final text while audio arrives, using the
  native incremental decoder. `balbal live` transcribes the microphone (`pip install 'balbal[live]'`) or plays a file as if live.
- `balbal serve` (`pip install 'balbal[server]'`): an OpenAI-compatible `POST /v1/audio/transcriptions` (json, text,
  verbose_json, srt, vtt), a live WebSocket at `/v1/stream`, and a browser microphone demo at `/`.
- `balbal wyoming` (`pip install 'balbal[wyoming]'`): speech-to-text for Home Assistant over the Wyoming protocol.
- Every word has a `confidence` (0-1). The result has `no_speech` when no word is confident: silence, noise, or a short word
  written over digital silence.
- `balbal run` takes folders, writes txt / json / srt / vtt files with `--format` and `--output-dir`, runs several processes
  with `--jobs` and resumes with `--skip-existing`.
- The transcribed text and word timings are the same as in 0.1.2.

## 0.1.2

- Long audio: balbal-v2 windows are now 30 s with 10 s overlap (as manas already had).

## 0.1.1

- Long audio: overlapping windows stitched on the CTC frame grid, decoded in one KenLM pass.

## 0.1.0

- First release: balbal-v2 and balbal-v2-manas on CPU, KenLM beam search, hotwords, digits for spoken numbers, word timestamps.
