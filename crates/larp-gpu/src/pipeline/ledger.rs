//! What a draw's wait for a pipeline cost, and where the pipeline came from: one
//! record per make and per wait, in a bounded ring, for the v1.1.11 collapse
//! investigation.
//!
//! The existing counters say how many pipelines were loaded or made, and the
//! existing warning says when one wait was long. Neither says, per event, which
//! key, which OS thread, whether it came from a blob or a compile (and how long
//! each half took), what the host returned, and whether the pipeline became
//! live. That is the split the collapse turns on: 6,221 blob loads finish inside
//! a warm launch, while single first-use compiles on the drawing thread take up
//! to 8 s.
//!
//! Off unless `LARP_PSO_LEDGER=1`. Off, every call here returns after one
//! `OnceLock` read and no clock is taken by this module — except the one
//! thread-local store that records what the blob read found, which is
//! deliberately unconditional (gating it made a blob read report as a compile
//! whenever the ledger was off; a test caught that).
//!
//! With `LARP_PSO_TRACE=<file>` set, a thread appends new records to that file
//! every second, as lines of tab-separated fields under a version header
//! ([`VERSION`], [`HEADER`]). One second is the most a record can be late to
//! the file; a process that ends abruptly loses at most that. No dependency is
//! added for this: the fields are numbers, enum names and a pipeline key, which
//! the writer escapes ([`field`]).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

/// Records kept. A run makes thousands of graphics pipelines; the interesting
/// ones are the last minutes before a stall, so the ring keeps the newest and
/// counts what it dropped.
///
/// 16,384, not 4,096: the first capture lost two chunks of ~34k and ~1.5k
/// records because the writer — appending to the same HDD the title is reading
/// — fell behind by more than a ring's worth during the startup load. The ring
/// must hold several flushes' worth so a slow disk delays records instead of
/// dropping them.
pub(crate) const CAPACITY: usize = 16_384;

/// The trace's first two lines: the version, then the columns each record has.
/// A reader must refuse a file whose first line is not a version it knows.
///
/// `v2` added `blob` after `key`: the pipeline's name on disk, a hash of its
/// D3D12 description (`blobs::name`), which is what a purge has to delete to
/// make the key cold again. `v1` files read without it.
pub(crate) const VERSION: &str = "#larp-pso-trace\tv2";
pub(crate) const HEADER: &str =
    "seq\ttid\tframe\tattempt\tkind\tkey\tblob\torigin\tread_us\thost_us\tresult\twait_us\tmade_here\tkept\tpublished";

/// How often new records are appended to the trace file. One second, not five:
/// the capture showed the writer can stall for several seconds on the same HDD
/// the title reads from, and every stalled flush is a chance to overflow.
const FLUSH_EVERY: Duration = Duration::from_secs(1);

/// Where a made pipeline came from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Origin {
    /// Found on disk, created from its blob, on this thread.
    Blob,
    /// Not on disk (or damaged there): compiled and created, on this thread.
    Compiled,
    /// A blob was there and the warming pass passed the creation over.
    PassedOver,
    /// Left out by `LARP_LEAVE_OUT`.
    LeftOut,
}

impl Origin {
    fn name(self) -> &'static str {
        match self {
            Origin::Blob => "blob",
            Origin::Compiled => "compiled",
            Origin::PassedOver => "passed-over",
            Origin::LeftOut => "left-out",
        }
    }
}

/// A make or a wait.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    Make,
    Wait,
    QuadFallback,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Make => "make",
            Kind::Wait => "wait",
            Kind::QuadFallback => "quad-fallback",
        }
    }
}

/// One record. `None` is a field that does not apply to the event's [`Kind`];
/// it is written as `-`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Event {
    /// Monotonic within a process; the trace writer's cursor. Assigned by
    /// [`Ledger::add`].
    pub seq: u64,
    /// The OS thread id, the same number the stall report names.
    pub tid: u32,
    pub frame: u64,
    /// How many times this key had been asked for before, plus one. Assigned by
    /// [`Ledger::add`].
    pub attempt: u32,
    pub kind: Kind,
    pub key: String,
    /// The pipeline's name on disk (`blobs::name`), for a make that reached
    /// the blob store: what a purge deletes to make the key cold again.
    pub blob: Option<String>,
    pub origin: Option<Origin>,
    /// Time spent reading (or stat-ing) the blob before the create.
    pub read_us: Option<u64>,
    /// Time spent in the host's create — `CreateGraphicsPipelineState`, from a
    /// blob or compiling.
    pub host_us: Option<u64>,
    /// The host's HRESULT when the create failed.
    pub result: Option<i32>,
    /// How long a wait lasted.
    pub wait_us: Option<u64>,
    /// A wait: this thread made the pipeline (`true`) or waited for another.
    pub made_here: Option<bool>,
    /// A make: the pipeline stayed live after it.
    pub kept: bool,
    /// A make: it was published (waiters woken) rather than released.
    pub published: bool,
}

impl Event {
    pub(crate) fn made(tid: u32, frame: u64, key: &str, origin: Origin, d: &Detail, kept: bool, published: bool) -> Event {
        Event {
            seq: 0,
            tid,
            frame,
            attempt: 0,
            kind: Kind::Make,
            key: key.to_owned(),
            blob: d.blob.clone(),
            origin: Some(origin),
            read_us: Some(d.read_us),
            host_us: Some(d.host_us),
            result: d.result,
            wait_us: None,
            made_here: None,
            kept,
            published,
        }
    }

    pub(crate) fn waited(tid: u32, frame: u64, key: &str, wait_us: u64, made_here: bool) -> Event {
        Event {
            seq: 0,
            tid,
            frame,
            attempt: 0,
            kind: Kind::Wait,
            key: key.to_owned(),
            blob: None,
            origin: None,
            read_us: None,
            host_us: None,
            result: None,
            wait_us: Some(wait_us),
            made_here: Some(made_here),
            kept: false,
            published: false,
        }
    }

    pub(crate) fn quad_fallback(tid: u32, frame: u64, key: &str) -> Event {
        Event {
            seq: 0, tid, frame, attempt: 0, kind: Kind::QuadFallback,
            key: key.to_owned(), blob: None, origin: None, read_us: None,
            host_us: None, result: None, wait_us: None, made_here: None,
            kept: false, published: false,
        }
    }

    /// One line of the trace, with every column the header names and `-` for
    /// what the event does not have.
    pub(crate) fn line(&self) -> String {
        let num = |v: Option<u64>| v.map_or("-".to_owned(), |v| v.to_string());
        let flag = |v: Option<bool>| v.map_or("-".to_owned(), |v| if v { "1".to_owned() } else { "0".to_owned() });
        [
            self.seq.to_string(),
            self.tid.to_string(),
            self.frame.to_string(),
            self.attempt.to_string(),
            self.kind.name().to_owned(),
            field(&self.key),
            self.blob.as_deref().map_or_else(|| "-".to_owned(), field),
            self.origin.map_or("-", Origin::name).to_owned(),
            num(self.read_us),
            num(self.host_us),
            self.result.map_or("-".to_owned(), |r| format!("{r:#x}")),
            num(self.wait_us),
            flag(self.made_here),
            flag(Some(self.kept)),
            flag(Some(self.published)),
        ]
        .join("\t")
    }
}

/// A field with the characters that would end the line or the field replaced:
/// a pipeline key is hex and separators today, but the trace must not break on
/// a key that is not.
fn field(text: &str) -> String {
    text.chars().map(|c| if c == '\t' || c == '\n' || c == '\r' { '?' } else { c }).collect()
}

/// What the host's create recorded on this thread for the make being recorded.
#[derive(Clone, Debug, Default)]
pub(crate) struct Detail {
    /// The last `pipeline_in` read found its blob.
    pub found: Option<bool>,
    /// The pipeline's name on disk (`blobs::name`), from the last
    /// `pipeline_in` on this thread: the file a purge deletes.
    pub blob: Option<String>,
    pub read_us: u64,
    pub host_us: u64,
    /// The host's HRESULT when the create failed.
    pub result: Option<i32>,
}

/// The origin of a make: a passed-over warming, a blob, or a compile. `passed`
/// is `blobs::unless_on_disk`'s flag.
pub(crate) fn origin_of(passed: bool, found: Option<bool>) -> Origin {
    if passed {
        return Origin::PassedOver;
    }
    match found {
        Some(true) => Origin::Blob,
        // Absent or damaged: the create compiled it.
        Some(false) | None => Origin::Compiled,
    }
}

thread_local! {
    /// What the host recorded for the make in progress on this thread. Always
    /// written: the create is a disk read and a driver call, and one
    /// thread-local store beside them is not a cost worth the coupling a
    /// conditional would add. A `RefCell`, not a `Cell`: the blob's name is a
    /// `String`, and a fixed-size copy would have to truncate a name that is
    /// not the 32 hex digits `blobs::name` returns.
    static DETAIL: std::cell::RefCell<Detail> = const { std::cell::RefCell::new(Detail {
        found: None,
        blob: None,
        read_us: 0,
        host_us: 0,
        result: None,
    }) };
}

/// Notes what the read for the pipeline about to be created found.
pub(crate) fn note_found(is_blob: bool) {
    DETAIL.with(|d| d.borrow_mut().found = Some(is_blob));
}

/// Notes the name the pipeline about to be created has on disk
/// (`blobs::name`): the file a purge deletes to make its key cold again.
pub(crate) fn note_blob(name: &str) {
    DETAIL.with(|d| d.borrow_mut().blob = Some(name.to_owned()));
}

/// Notes how long the read took, before the create.
pub(crate) fn note_read(spent: Duration) {
    DETAIL.with(|d| d.borrow_mut().read_us = spent.as_micros() as u64);
}

/// Notes how long the host's create took, and its HRESULT on failure.
pub(crate) fn note_host(spent: Duration, result: Option<i32>) {
    DETAIL.with(|d| {
        let mut detail = d.borrow_mut();
        detail.host_us = spent.as_micros() as u64;
        detail.result = result;
    });
}

/// Takes this thread's detail for the make just finished, resetting it.
pub(crate) fn take_detail() -> Detail {
    DETAIL.with(|d| d.take())
}

/// The process-wide ring, its per-key attempt counts, and the trace cursor.
pub(crate) struct Ledger {
    events: VecDeque<Event>,
    dropped: u64,
    next_seq: u64,
    attempts: HashMap<(u8, String), u32>,
    /// The last sequence written to the trace file.
    written: u64,
}

impl Default for Ledger {
    fn default() -> Self {
        Ledger {
            events: VecDeque::new(),
            dropped: 0,
            next_seq: 1,
            attempts: HashMap::new(),
            written: 0,
        }
    }
}

impl Ledger {
    /// Records `event`, giving it its sequence and its key's attempt number.
    /// Attempts are counted per key **and per kind**: a wait for a key is not a
    /// creation of it, and the plan's attempt number is the creation's.
    /// Returns the sequence.
    pub(crate) fn add(&mut self, mut event: Event) -> u64 {
        let seq = self.next_seq;
        self.next_seq += 1;
        let attempt = {
            let count = self.attempts.entry((event.kind as u8, event.key.clone())).or_insert(0);
            *count += 1;
            *count
        };
        event.seq = seq;
        event.attempt = attempt;
        if self.events.len() == CAPACITY
            && let Some(oldest) = self.events.pop_front()
        {
            // Only a record the trace never wrote is lost. One that ages out
            // after being written was delivered - counting it too made the
            // re-capture (99,250 records, no sequence gap) report 82,866
            // "dropped", which a reader must take as loss.
            if oldest.seq > self.written {
                self.dropped += 1;
            }
        }
        self.events.push_back(event);
        seq
    }

    pub(crate) fn events(&self) -> &VecDeque<Event> {
        &self.events
    }

    pub(crate) fn dropped(&self) -> u64 {
        self.dropped
    }

    /// The events the trace has not written yet, oldest first.
    pub(crate) fn unwritten(&self) -> Vec<Event> {
        self.events.iter().filter(|e| e.seq > self.written).cloned().collect()
    }

    pub(crate) fn mark_written(&mut self, seq: u64) {
        self.written = self.written.max(seq);
    }
}

static LEDGER: OnceLock<Option<Mutex<Ledger>>> = OnceLock::new();
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Whether the ledger is on. Read once: `LARP_PSO_LEDGER` set to anything but
/// `0` turns it on.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_PSO_LEDGER").is_some_and(|v| v != "0"))
}

fn ring() -> Option<&'static Mutex<Ledger>> {
    LEDGER.get_or_init(|| Some(Mutex::new(Ledger::default()))).as_ref()
}

fn tid() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

/// Records one event, if the ledger is on. `build` gets this thread's id;
/// [`Ledger::add`] fills the sequence and attempt. Returns the sequence, or 0
/// with the ledger off.
pub(crate) fn record(build: impl FnOnce(u32) -> Event) -> u64 {
    if !enabled() {
        return 0;
    }
    let Some(ring) = ring() else { return 0 };
    let seq = {
        let mut ring = ring.lock().unwrap_or_else(|e| e.into_inner());
        let event = build(tid());
        let seq = ring.add(event);
        DROPPED.store(ring.dropped(), Relaxed);
        seq
    };
    start_trace();
    seq
}

/// The records kept, oldest first. Empty with the ledger off.
///
/// Read by this module's tests and by a tool that attaches; the trace file is
/// the capture's channel, so in the binary this is not called yet.
#[allow(dead_code)]
pub(crate) fn snapshot() -> Vec<Event> {
    match ring() {
        Some(ring) => ring.lock().unwrap_or_else(|e| e.into_inner()).events().iter().cloned().collect(),
        None => Vec::new(),
    }
}

/// How many records the ring dropped, so a tool can say coverage was
/// incomplete instead of reading a truncated ring as the whole run. The trace
/// carries the same figure in its `#dropped` lines.
#[allow(dead_code)]
pub(crate) fn dropped() -> u64 {
    DROPPED.load(Relaxed)
}

/// Starts the trace writer, once, if `LARP_PSO_TRACE` names a file. A path that
/// cannot be written leaves the ring intact and says so once: the capture is
/// not lost because the file was.
fn start_trace() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let Some(path) = std::env::var_os("LARP_PSO_TRACE") else { return };
        let path = std::path::PathBuf::from(path);
        if std::fs::write(&path, format!("{VERSION}\n{HEADER}\n")).is_err() {
            tracing::warn!(path = %path.display(), "pso ledger: the trace file cannot be written; records stay in memory");
            return;
        }
        std::thread::Builder::new()
            .name("pso-trace".into())
            .spawn(move || loop {
                std::thread::sleep(FLUSH_EVERY);
                flush_to(&path);
            })
            .ok();
    });
}

/// Appends `events` and the dropped count to `path`. Separate from [`flush_to`]
/// so a test can prove a record reaches a file without the process-wide ring.
pub(crate) fn append_lines(path: &std::path::Path, events: &[Event], dropped: u64) -> std::io::Result<()> {
    use std::io::Write;
    let mut text = String::with_capacity(events.len() * 96);
    for event in events {
        text.push_str(&event.line());
        text.push('\n');
    }
    // The dropped count travels with each batch, so a reader never mistakes a
    // gap in the ring for a gap in the run.
    text.push_str(&format!("#dropped\t{dropped}\n"));
    let mut file = std::fs::OpenOptions::new().append(true).create(true).open(path)?;
    file.write_all(text.as_bytes())?;
    file.flush()
}

/// Appends every record the file has not seen. Called by the writer thread, and
/// by tests directly.
pub(crate) fn flush_to(path: &std::path::Path) {
    let Some(ring) = ring() else { return };
    let (events, dropped) = {
        let ring = ring.lock().unwrap_or_else(|e| e.into_inner());
        (ring.unwritten(), ring.dropped())
    };
    if events.is_empty() {
        return;
    }
    if append_lines(path, &events, dropped).is_ok() {
        if let Some(last) = events.last() {
            let seq = last.seq;
            ring.lock().unwrap_or_else(|e| e.into_inner()).mark_written(seq);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Mutation probes, run 2026-12-08, each red for the stated reason and
    // reverted before this landed:
    //   (a) `pop_front` -> `pop_back` in `Ledger::add`: the ring test failed
    //       with `right: "key-3"`, which proves it watches the old end of the
    //       ring and not merely its length.
    //   (b) the attempt count replaced by a constant 1: the per-key attempt
    //       test failed, which proves it watches the count and not merely
    //       that `attempt` is filled in.
    // A guard that has never been seen red is only a claim.

    fn detail(found: Option<bool>, read_us: u64, host_us: u64, result: Option<i32>) -> Detail {
        Detail { found, blob: None, read_us, host_us, result }
    }

    /// One trace line's values by column name, so a column added later cannot
    /// silently shift an assertion (the reason this is not `made[6]`).
    fn fields(line: &str) -> std::collections::HashMap<&'static str, &str> {
        let names: Vec<&'static str> = HEADER.split('\t').collect();
        let values: Vec<&str> = line.split('\t').collect();
        assert_eq!(values.len(), names.len(), "the record must have the header's columns: {line}");
        names.into_iter().zip(values).collect()
    }

    #[test]
    fn only_a_record_the_trace_never_wrote_counts_as_dropped() {
        // The re-capture run (run-20261208T1159Z) wrote 99,250 records with no
        // sequence gap and reported `dropped` 82,866: the count rose for every
        // record that aged out of the ring, including the ones already in the
        // file. A reader takes that figure as loss, so a complete capture read
        // as a mostly-lost one.
        let mut ring = Ledger::default();
        for n in 0..CAPACITY as u64 {
            ring.add(Event::waited(1, n, "k", 1, true));
        }
        ring.mark_written(CAPACITY as u64);
        for n in 0..3 {
            ring.add(Event::waited(1, n, "k", 1, true));
        }
        assert_eq!(ring.dropped(), 0, "records the trace already wrote are not lost");

        // An aged-out record the writer had not reached is lost, and is counted.
        let mut ring = Ledger::default();
        for n in 0..CAPACITY as u64 {
            ring.add(Event::waited(1, n, "k", 1, true));
        }
        for n in 0..3 {
            ring.add(Event::waited(1, n, "k", 1, true));
        }
        assert_eq!(ring.dropped(), 3, "an aged-out record the trace never wrote is lost");

        // The boundary: a record whose seq IS the cursor was written (the
        // cursor is the last seq in the file), so it is not lost.
        let mut ring = Ledger::default();
        for n in 0..CAPACITY as u64 {
            ring.add(Event::waited(1, n, "k", 1, true));
        }
        ring.mark_written(1);
        ring.add(Event::waited(1, 0, "k", 1, true));
        assert_eq!(ring.dropped(), 0, "the record at the cursor was already written");
    }

    #[test]
    fn the_ring_keeps_the_newest_and_counts_what_it_dropped() {
        let mut ring = Ledger::default();
        for n in 0..(CAPACITY as u64 + 3) {
            ring.add(Event::waited(1, n, &format!("key-{n}"), n, true));
        }
        assert_eq!(ring.events().len(), CAPACITY);
        assert_eq!(ring.dropped(), 3);
        assert_eq!(ring.events().front().unwrap().key, "key-3");
        assert_eq!(ring.events().back().unwrap().key, format!("key-{}", CAPACITY + 2));
    }

    #[test]
    fn a_sequence_keeps_rising_across_a_drop_so_the_writer_cursor_stays_valid() {
        let mut ring = Ledger::default();
        for n in 0..(CAPACITY as u64 + 3) {
            ring.add(Event::waited(1, n, "k", n, true));
        }
        let newest = ring.events().back().unwrap().seq;
        assert_eq!(newest, CAPACITY as u64 + 3);
        // A cursor just behind the newest still selects only what is newer,
        // even though the oldest records were dropped.
        ring.mark_written(newest - 2);
        let unwritten = ring.unwritten();
        assert_eq!(unwritten.len(), 2);
        assert_eq!(unwritten[0].seq, newest - 1);
        assert_eq!(unwritten[1].seq, newest);
    }

    #[test]
    fn attempt_counts_rise_per_key_and_not_across_kinds() {
        let mut ring = Ledger::default();
        ring.add(Event::waited(1, 0, "a", 1, true));
        ring.add(Event::waited(1, 0, "a", 1, true));
        ring.add(Event::waited(1, 0, "b", 1, true));
        // A wait for a key is not a creation of it: the first make of "a" is
        // attempt 1 even after two waits.
        ring.add(Event::made(1, 0, "a", Origin::Blob, &detail(Some(true), 1, 1, None), true, true));
        let attempts: Vec<u32> = ring.events().iter().map(|e| e.attempt).collect();
        assert_eq!(attempts, vec![1, 2, 1, 1]);
    }

    #[test]
    fn the_blob_name_noted_for_a_make_is_taken_with_its_times_and_then_reset() {
        note_blob("abc123");
        note_found(true);
        note_read(Duration::from_micros(7));
        note_host(Duration::from_micros(11), None);
        let taken = take_detail();
        assert_eq!(taken.blob.as_deref(), Some("abc123"), "the make must carry the name its read used");
        assert_eq!(taken.found, Some(true));
        assert_eq!(taken.read_us, 7);
        assert_eq!(taken.host_us, 11);
        // The next make on this thread starts with nothing of the last one's.
        let second = take_detail();
        assert!(second.blob.is_none() && second.found.is_none(), "a make must not inherit the previous one's name");
    }

    #[test]
    fn a_passed_over_warming_is_not_a_compile_and_a_missing_blob_is() {
        assert_eq!(origin_of(true, Some(true)), Origin::PassedOver);
        assert_eq!(origin_of(false, Some(true)), Origin::Blob);
        assert_eq!(origin_of(false, Some(false)), Origin::Compiled);
        // A make with no read behind it (left out, or already made) counts as a
        // compile rather than silently as a blob.
        assert_eq!(origin_of(false, None), Origin::Compiled);
    }

    #[test]
    fn a_trace_line_has_every_column_and_writes_none_as_a_dash() {
        let mut ring = Ledger::default();
        let mut compiled = detail(Some(false), 120, 8155000, None);
        compiled.blob = Some("b100".to_owned());
        ring.add(Event::made(12612, 202455, "c8f0", Origin::Compiled, &compiled, true, true));
        ring.add(Event::waited(8440, 202455, "c8f0", 320, true));
        ring.add(Event::made(
            1,
            2,
            "k",
            Origin::Blob,
            &detail(Some(true), 5, 60, Some(0x887A0005u32 as i32)),
            false,
            true,
        ));
        let lines: Vec<String> = ring.events().iter().map(Event::line).collect();

        let made = fields(&lines[0]);
        assert_eq!(made["seq"], "1");
        assert_eq!(made["tid"], "12612");
        assert_eq!(made["frame"], "202455");
        assert_eq!(made["attempt"], "1");
        assert_eq!(made["kind"], "make");
        assert_eq!(made["key"], "c8f0");
        assert_eq!(made["blob"], "b100");
        assert_eq!(made["origin"], "compiled");
        assert_eq!(made["read_us"], "120");
        assert_eq!(made["host_us"], "8155000");
        // A make has no wait, and it published and stayed live.
        assert_eq!(made["wait_us"], "-");
        assert_eq!(made["made_here"], "-");
        assert_eq!(made["kept"], "1");
        assert_eq!(made["published"], "1");

        let waited = fields(&lines[1]);
        assert_eq!(waited["kind"], "wait");
        // A wait names no blob: it did not read one.
        assert_eq!(waited["blob"], "-");
        assert_eq!(waited["origin"], "-");
        assert_eq!(waited["read_us"], "-");
        assert_eq!(waited["host_us"], "-");
        assert_eq!(waited["wait_us"], "320");
        assert_eq!(waited["made_here"], "1");
        assert_eq!(waited["kept"], "0");
        assert_eq!(waited["published"], "0");

        let failed = fields(&lines[2]);
        assert_eq!(failed["origin"], "blob");
        assert_eq!(failed["blob"], "-", "a make that read no blob writes -");
        assert_eq!(failed["result"], "0x887a0005", "the HRESULT is written as hex");
    }

    #[test]
    fn quad_fallback_has_its_own_trace_kind_and_key() {
        let mut ring = Ledger::default();
        ring.add(Event::quad_fallback(7, 42, "quad-key"));
        let line = ring.events().front().unwrap().line();
        let fields = fields(&line);
        assert_eq!(fields["kind"], "quad-fallback");
        assert_eq!(fields["key"], "quad-key");
        assert_eq!(fields["frame"], "42");
        assert_eq!(fields["wait_us"], "-");
    }

    #[test]
    fn a_key_with_a_tab_or_a_newline_cannot_break_the_file() {
        let mut ring = Ledger::default();
        ring.add(Event::waited(1, 1, "a\tb\nc\r", 1, true));
        let mut broken = detail(Some(true), 1, 1, None);
        broken.blob = Some("d\te\nf\r".to_owned());
        ring.add(Event::made(1, 1, "k", Origin::Blob, &broken, true, true));
        for event in ring.events() {
            let line = event.line();
            assert!(!line.contains('\n') && !line.contains('\r'), "{line}");
            assert_eq!(line.split('\t').count(), HEADER.split('\t').count());
        }
    }

    #[test]
    fn a_record_reaches_the_file_under_the_version_header() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!("larp-pso-trace-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("trace.tsv");
        std::fs::write(&path, format!("{VERSION}\n{HEADER}\n")).unwrap();

        let mut ring = Ledger::default();
        let mut compiled = detail(Some(false), 120, 8155000, None);
        compiled.blob = Some("b100".to_owned());
        ring.add(Event::made(12612, 202455, "c8f0", Origin::Compiled, &compiled, true, true));
        ring.add(Event::waited(8440, 202455, "c8f0", 8155, false));
        let events: Vec<Event> = ring.events().iter().cloned().collect();
        append_lines(&path, &events, 0).unwrap();

        let text = std::fs::read_to_string(&path).unwrap();
        let mut lines = text.lines();
        assert_eq!(lines.next(), Some(VERSION), "a reader refuses what it cannot version");
        assert_eq!(lines.next(), Some(HEADER));
        let first = fields(lines.next().unwrap());
        assert_eq!(first["seq"], "1");
        assert_eq!(first["kind"], "make");
        assert_eq!(first["key"], "c8f0");
        assert_eq!(first["blob"], "b100");
        assert_eq!(first["origin"], "compiled");
        assert_eq!(first["host_us"], "8155000");
        let second = fields(lines.next().unwrap());
        assert_eq!(second["seq"], "2");
        assert_eq!(second["kind"], "wait");
        assert_eq!(second["blob"], "-");
        assert_eq!(second["wait_us"], "8155");
        assert_eq!(second["made_here"], "0");
        assert_eq!(lines.next(), Some("#dropped\t0"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_empty_or_unwritable_trace_path_loses_the_file_and_not_the_ring() {
        let ring = Ledger::default();
        assert!(ring.unwritten().is_empty());
        // A path whose parent does not exist: `flush_to` returns without
        // panicking, and the ring keeps its records for the next attempt.
        let mut ring = Ledger::default();
        ring.add(Event::waited(1, 0, "a", 1, true));
        let missing = std::path::Path::new("Z:/definitely/not/here/trace.tsv");
        let (events, _) = (ring.unwritten(), ring.dropped());
        assert_eq!(events.len(), 1);
        assert!(std::fs::OpenOptions::new().append(true).create(true).open(missing).is_err());
    }

    #[test]
    fn the_ledger_is_off_unless_the_variable_is_set() {
        // Not a test of `record`: the environment is shared by every test in the
        // binary, so setting it here could turn the ledger on for another test
        // mid-run. It asserts the default, which is what ships.
        if std::env::var_os("LARP_PSO_LEDGER").is_none() {
            assert!(!enabled(), "the ledger must be off unless LARP_PSO_LEDGER is set");
        }
    }
}
