//! Bounded submission history for the host's graphics, compute and upload fences.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fence {
    Graphics,
    Compute,
    Copy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Event {
    Execute { lists: usize },
    SignalRequested,
    SignalQueued,
    WaitEntered { id: u64, consumer: &'static str },
    WaitExited { id: u64, consumer: &'static str, elapsed_ms: u64 },
}

#[derive(Clone, Copy)]
struct Record {
    fence: Fence,
    // The fence and its monotonically increasing value identify a submission
    // group. Several upload lists can share one signal and therefore one value.
    value: u64,
    at_ms: u64,
    event: Event,
}

impl Fence {
    pub(crate) const fn host(queue: usize) -> Self {
        if queue == 0 { Self::Graphics } else { Self::Compute }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Graphics => "graphics",
            Self::Compute => "compute",
            Self::Copy => "copy",
        }
    }
}

use std::collections::VecDeque;
use std::sync::Mutex;

const CAPACITY: usize = 256;
static JOURNAL: Mutex<Journal> = Mutex::new(Journal::new());

/// The fences the report prints, in the order `host::stall_fence_report`
/// samples them: graphics, compute, copy.
pub(crate) const FENCES: [Fence; 3] = [Fence::Graphics, Fence::Compute, Fence::Copy];

struct Journal {
    records: [VecDeque<Record>; 3],
    overwritten: [u64; 3],
}

impl Journal {
    const fn new() -> Self {
        Self { records: [const { VecDeque::new() }; 3], overwritten: [0; 3] }
    }

    fn push(&mut self, record: Record) {
        let index = record.fence as usize;
        let records = &mut self.records[index];
        if records.len() == CAPACITY {
            records.pop_front();
            self.overwritten[index] += 1;
        }
        records.push_back(record);
    }
}

pub(crate) fn note(fence: Fence, value: u64, at_ms: u64, event: Event) {
    // A note is a few dozen nanoseconds and the report runs only at a stall,
    // so this waits for the journal rather than dropping the note: a lost
    // `SignalQueued` would read as "the signal was never queued", which is the
    // one distinction the report exists to make. The lock is a leaf.
    JOURNAL.lock().unwrap_or_else(|e| e.into_inner()).push(Record { fence, value, at_ms, event });
}

pub(crate) fn report(completed: [Option<u64>; 3]) -> Vec<String> {
    let (records, overwritten) = {
        let journal = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
        (journal.records.clone(), journal.overwritten)
    };
    FENCES
        .into_iter()
        .map(|fence| {
            let n = fence as usize;
            let records: Vec<_> = records[n].iter().copied().collect();
            describe(fence, completed[n], &records, overwritten[n])
        })
        .collect()
}

fn value_text(value: Option<u64>) -> String {
    value.map_or_else(|| "unavailable".into(), |value| value.to_string())
}

fn describe(fence: Fence, completed: Option<u64>, records: &[Record], overwritten: u64) -> String {
    let latest = |event| records.iter().rev().find(|record| record.event == event).map(|record| record.value);
    let requested = latest(Event::SignalRequested);
    let submitted = latest(Event::SignalQueued);
    let mut line = format!(
        "{} fence: requested={} submitted={} completed={} history lost={overwritten}",
        fence.name(), value_text(requested), value_text(submitted), value_text(completed),
    );
    if let Some(done) = completed {
        describe_progress(&mut line, records, done, requested, submitted);
    }
    describe_waits(&mut line, records);
    line
}

fn describe_waits(line: &mut String, records: &[Record]) {
    use std::fmt::Write;

    let mut returned = std::collections::HashSet::new();
    let mut latest_return = true;
    for record in records.iter().rev() {
        match record.event {
            Event::WaitEntered { id, consumer } if !returned.contains(&id) => {
                let _ = write!(line, "; {consumer} awaited={} entered at {}ms (no return recorded)", record.value, record.at_ms);
            }
            Event::WaitExited { id, consumer, elapsed_ms } => {
                returned.insert(id);
                // For a GPU consumer the API return queues the dependency.
                // The completion sample above says whether the GPU met it.
                if std::mem::take(&mut latest_return) {
                    let _ = write!(line, "; {consumer} awaited={} API returned after {elapsed_ms}ms at {}ms", record.value, record.at_ms);
                }
            }
            _ => {}
        }
    }
}

fn describe_progress(
    line: &mut String, records: &[Record], done: u64, requested: Option<u64>, submitted: Option<u64>,
) {
    use std::fmt::Write;

    let first = records.iter().find(|record| record.value > done && matches!(record.event, Event::Execute { .. }));
    if let Some(first) = first {
        if !records.iter().any(|record| record.value == first.value && record.event == Event::SignalQueued) {
            let _ = write!(
                line,
                "; first unfinished submission=unknown; execute attempt={} (no queued signal)",
                first.value
            );
        } else if Some(first.value) == done.checked_add(1) {
            let _ = write!(line, "; first unfinished submission={}", first.value);
        } else {
            let _ = write!(line, "; first unfinished submission=unknown; oldest retained unfinished={}", first.value);
        }
        let lists: usize = records.iter().filter_map(|record| match record.event {
            Event::Execute { lists } if record.value == first.value => Some(lists),
            _ => None,
        }).sum();
        let _ = write!(line, " lists={lists} execute entered at {}ms", first.at_ms);
    } else if submitted.is_some_and(|value| value <= done) && requested == submitted {
        // Every signal the queue was asked to make has completed and no
        // request is outstanding. A ring overwrite only drops older records;
        // the latest request and signal are the newest, so they cannot be the
        // ones lost. Sends that carry no fence value are outside this history.
        line.push_str("; all recorded work completed; sends without a fence value are not in this history");
    } else {
        line.push_str("; first unfinished submission=unknown");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn copy(value: u64, at_ms: u64, event: Event) -> Record {
        Record { fence: Fence::Copy, value, at_ms, event }
    }

    #[test]
    fn stalled_copy_report_identifies_the_consumer_and_first_unfinished_submission() {
        let records = [
            copy(1229, 30, Event::SignalQueued),
            copy(1230, 31, Event::Execute { lists: 2 }),
            copy(1230, 32, Event::SignalRequested),
            copy(1230, 33, Event::SignalQueued),
            copy(1234, 34, Event::SignalRequested),
            copy(1230, 35, Event::WaitEntered { id: 1, consumer: "graphics queue" }),
            copy(1230, 36, Event::WaitExited { id: 1, consumer: "graphics queue", elapsed_ms: 1 }),
        ];
        let line = describe(Fence::Copy, Some(1229), &records, 0);
        assert!(line.contains("copy fence"), "{line}");
        assert!(line.contains("requested=1234 submitted=1230 completed=1229"), "{line}");
        assert!(line.contains("first unfinished submission=1230"), "{line}");
        assert!(line.contains("lists=2"), "{line}");
        assert!(line.contains("graphics queue awaited=1230"), "{line}");
    }

    #[test]
    fn execute_without_a_queued_signal_does_not_prove_a_submission() {
        let records = [
            copy(1229, 30, Event::SignalQueued),
            copy(1230, 31, Event::Execute { lists: 2 }),
            copy(1230, 32, Event::SignalRequested),
        ];
        let line = describe(Fence::Copy, Some(1229), &records, 0);
        assert!(line.contains("first unfinished submission=unknown"), "{line}");
        assert!(line.contains("execute attempt=1230 (no queued signal)"), "{line}");
        assert!(line.contains("lists=2"), "{line}");
    }

    #[test]
    fn returned_wait_does_not_hide_an_earlier_wait_still_in_progress() {
        let records = [
            copy(8, 1, Event::WaitEntered { id: 1, consumer: "the relay" }),
            copy(8, 2, Event::WaitEntered { id: 2, consumer: "graphics queue" }),
            copy(8, 3, Event::WaitExited { id: 2, consumer: "graphics queue", elapsed_ms: 1 }),
        ];
        let line = describe(Fence::Copy, Some(7), &records, 0);
        assert!(line.contains("the relay awaited=8 entered at 1ms (no return recorded)"), "{line}");
        assert!(line.contains("graphics queue awaited=8 API returned"), "{line}");
        assert!(!line.contains("graphics queue awaited=8 entered"), "{line}");
    }

    #[test]
    fn a_signal_requested_but_not_queued_is_not_completed() {
        let records = [copy(8, 2, Event::SignalQueued), copy(9, 3, Event::SignalRequested)];
        let line = describe(Fence::Copy, Some(8), &records, 0);
        assert!(line.contains("first unfinished submission=unknown"), "{line}");
        assert!(!line.contains("all recorded work completed"), "{line}");
    }

    #[test]
    fn a_busy_fence_cannot_overwrite_another_fences_history() {
        let mut journal = Journal::new();
        journal.push(copy(1, 1, Event::SignalQueued));
        for value in 1..=CAPACITY as u64 + 1 {
            journal.push(Record { fence: Fence::Graphics, value, at_ms: value, event: Event::SignalQueued });
        }
        let copy = Fence::Copy as usize;
        let graphics = Fence::Graphics as usize;
        assert_eq!(journal.records[copy].len(), 1);
        assert_eq!(journal.overwritten[copy], 0);
        assert_eq!(journal.records[graphics].len(), CAPACITY);
        assert_eq!(journal.records[graphics].front().unwrap().value, 2);
        assert_eq!(journal.overwritten[graphics], 1);
    }

    #[test]
    fn completed_work_and_missing_history_are_distinct() {
        let records = [
            copy(8, 2, Event::Execute { lists: 1 }),
            copy(8, 3, Event::SignalRequested),
            copy(8, 4, Event::SignalQueued),
        ];
        assert!(describe(Fence::Copy, Some(8), &records, 0).contains("all recorded work completed"));
        // A caught-up fence whose ring overwrote older records is still caught
        // up: only the newest request and signal matter for "all completed".
        assert!(describe(Fence::Copy, Some(8), &records, 7).contains("all recorded work completed"));
        let line = describe(Fence::Copy, Some(5), &records, 2);
        assert!(line.contains("history lost=2"), "{line}");
        assert!(line.contains("first unfinished submission=unknown"), "{line}");
        assert!(line.contains("oldest retained unfinished=8"), "{line}");
        assert!(describe(Fence::Copy, None, &records, 0).contains("completed=unavailable"));
    }
}
