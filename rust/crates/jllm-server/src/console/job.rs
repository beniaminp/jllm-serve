//! Port of `web/models/Job.java` and the two small executors `ModelManager` uses (two download threads, one load
//! thread; Java `Executors.newFixedThreadPool(2)` / `newSingleThreadExecutor`).
#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobKind {
    Download,
    Load,
}

impl JobKind {
    pub fn name(self) -> &'static str {
        match self {
            JobKind::Download => "DOWNLOAD",
            JobKind::Load => "LOAD",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobState {
    Queued,
    Running,
    Done,
    Failed,
    Cancelled,
}

impl JobState {
    pub fn name(self) -> &'static str {
        match self {
            JobState::Queued => "QUEUED",
            JobState::Running => "RUNNING",
            JobState::Done => "DONE",
            JobState::Failed => "FAILED",
            JobState::Cancelled => "CANCELLED",
        }
    }
    pub fn finished(self) -> bool {
        matches!(self, JobState::Done | JobState::Failed | JobState::Cancelled)
    }
}

/// `Job.View` (JSON field order: id, kind, model, source, state, phase, error, created, finished,
/// downloadedBytes, totalBytes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JobView {
    pub id: String,
    pub kind: JobKind,
    pub model: String,
    pub source: String,
    pub state: JobState,
    pub phase: String,
    pub error: Option<String>,
    pub created: i64,
    pub finished: i64,
    pub downloaded_bytes: i64,
    pub total_bytes: i64,
}

/// Directory the expected files land in and their sizes (name, bytes).
type Expected = (PathBuf, Vec<(String, i64)>);

struct JobInner {
    state: JobState,
    phase: String,
    error: Option<String>,
    finished: i64,
}

pub struct Job {
    pub id: String,
    pub kind: JobKind,
    pub model: String,
    pub source: String,
    created: i64,
    inner: Mutex<JobInner>,
    /// Directory the expected files land in, and their sizes by name relative to it.
    expected: Mutex<Option<Expected>>,
    cancelled: AtomicBool,
}

fn now_ms() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64)
}

impl Job {
    pub fn new(id: String, kind: JobKind, model: String, source: String) -> Job {
        Job {
            id,
            kind,
            model,
            source,
            created: now_ms(),
            inner: Mutex::new(JobInner {
                state: JobState::Queued,
                phase: "queued".into(),
                error: None,
                finished: 0,
            }),
            expected: Mutex::new(None),
            cancelled: AtomicBool::new(false),
        }
    }

    pub fn expect(&self, dir: &Path, files: Vec<(String, i64)>) {
        *self.expected.lock().unwrap_or_else(|e| e.into_inner()) = Some((dir.to_path_buf(), files));
    }

    pub fn state(&self) -> JobState {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).state
    }

    pub fn finished(&self) -> bool {
        self.state().finished()
    }

    pub fn phase(&self) -> String {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).phase.clone()
    }

    pub fn set_phase(&self, phase: &str) {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).phase = phase.to_string();
    }

    pub fn start_running(&self) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.state = JobState::Running;
        st.phase = "starting".into();
    }

    pub fn finish(&self, state: JobState, error: Option<String>) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.state = state;
        st.error = error;
        st.finished = now_ms();
        st.phase = match state {
            JobState::Done => "done".into(),
            JobState::Failed => "failed".into(),
            JobState::Cancelled => "cancelled".into(),
            _ => st.phase.clone(),
        };
    }

    /// Asks a running job to stop (Java `Future.cancel(true)` interrupts the thread). Queued jobs are marked
    /// cancelled at once by [`ModelManager::cancel`].
    pub fn request_cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn cancel_requested(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub fn view(&self) -> JobView {
        let st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut total = -1i64;
        let mut have = -1i64;
        {
            let exp = self.expected.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((dir, files)) = exp.as_ref()
                && !files.is_empty()
            {
                total = 0;
                have = 0;
                for (name, size) in files {
                    let size = (*size).max(0);
                    total += size;
                    have += size.min(size_on_disk(&dir.join(name)));
                }
            }
        }
        JobView {
            id: self.id.clone(),
            kind: self.kind,
            model: self.model.clone(),
            source: self.source.clone(),
            state: st.state,
            phase: st.phase.clone(),
            error: st.error.clone(),
            created: self.created,
            finished: st.finished,
            downloaded_bytes: have,
            total_bytes: total,
        }
    }
}

fn size_on_disk(p: &Path) -> i64 {
    if p.is_file()
        && let Ok(m) = std::fs::metadata(p)
    {
        return m.len() as i64;
    }
    if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
        let part = p.with_file_name(format!("{name}.incomplete"));
        if part.is_file()
            && let Ok(m) = std::fs::metadata(&part)
        {
            return m.len() as i64;
        }
    }
    0
}

type Task = Box<dyn FnOnce() + Send + 'static>;

struct Queue {
    tasks: Mutex<VecDeque<Task>>,
    cv: Condvar,
    closed: AtomicBool,
}

/// A tiny fixed-size worker pool (Java `ExecutorService`). Used for downloads (2) and loads (1).
pub struct WorkerPool {
    queue: Arc<Queue>,
    handles: Mutex<Vec<JoinHandle<()>>>,
}

impl WorkerPool {
    pub fn new(threads: usize, name: &str) -> WorkerPool {
        let queue = Arc::new(Queue {
            tasks: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
            closed: AtomicBool::new(false),
        });
        let mut handles = Vec::new();
        for i in 0..threads.max(1) {
            let q = queue.clone();
            let n = format!("{name}{}", i + 1);
            handles.push(thread::Builder::new().name(n).spawn(move || worker(q)).expect("spawn worker"));
        }
        WorkerPool { queue, handles: Mutex::new(handles) }
    }

    pub fn submit(&self, task: impl FnOnce() + Send + 'static) {
        let mut tasks = self.queue.tasks.lock().unwrap_or_else(|e| e.into_inner());
        if self.queue.closed.load(Ordering::Acquire) {
            return;
        }
        tasks.push_back(Box::new(task));
        self.queue.cv.notify_one();
    }
}

fn worker(q: Arc<Queue>) {
    loop {
        let task = {
            let mut tasks = q.tasks.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if q.closed.load(Ordering::Acquire) {
                    return;
                }
                if let Some(t) = tasks.pop_front() {
                    break t;
                }
                let (g, _) = q
                    .cv
                    .wait_timeout(tasks, Duration::from_millis(50))
                    .unwrap_or_else(|e| e.into_inner());
                tasks = g;
            }
        };
        task();
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        // Java uses daemon threads and shutdownNow(): queued work is dropped, a running task is not waited for
        // (a Hub download may be blocked on the network). Dropping the handles detaches the workers.
        self.queue.closed.store(true, Ordering::Release);
        self.queue.tasks.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.queue.cv.notify_all();
        self.handles.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn progress_reads_files_and_incomplete_parts() {
        let dir = tempfile::tempdir().unwrap();
        let job = Job::new("job-1".into(), JobKind::Download, "m".into(), "src".into());
        let v = job.view();
        assert_eq!((v.state, v.phase.as_str(), v.error, v.downloaded_bytes, v.total_bytes), (JobState::Queued, "queued", None, -1, -1));
        fs::write(dir.path().join("a.bin"), [0u8; 40]).unwrap();
        fs::write(dir.path().join("b.bin.incomplete"), [0u8; 25]).unwrap();
        job.expect(dir.path(), vec![("a.bin".into(), 100), ("b.bin".into(), 50), ("c.bin".into(), -1)]);
        let v = job.view();
        assert_eq!((v.downloaded_bytes, v.total_bytes), (65, 150));
        job.start_running();
        assert_eq!((job.state(), job.phase().as_str()), (JobState::Running, "starting"));
        job.set_phase("downloading");
        assert_eq!(job.phase(), "downloading");
        job.finish(JobState::Done, None);
        let v = job.view();
        assert_eq!((v.state, v.phase.as_str(), v.error), (JobState::Done, "done", None));
        assert!(v.finished > 0);
        let j2 = Job::new("job-2".into(), JobKind::Load, "m".into(), "src".into());
        j2.finish(JobState::Failed, Some("boom".into()));
        let v = j2.view();
        assert_eq!((v.state, v.phase.as_str(), v.error.as_deref()), (JobState::Failed, "failed", Some("boom")));
        assert_eq!(JobKind::Download.name(), "DOWNLOAD");
        assert_eq!(JobState::Cancelled.name(), "CANCELLED");
    }
}
