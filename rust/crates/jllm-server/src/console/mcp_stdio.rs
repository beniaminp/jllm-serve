//! Port of `web/mcp/StdioTransport.java`: an MCP server started as a child process, speaking newline-delimited
//! JSON-RPC on stdin / stdout. Its stderr is logged and the last lines are kept for the exit error.
#![forbid(unsafe_code)]

use super::chat_support::{is_java_blank, strip_java};
use super::log_buffer;
use super::mcp_transport::{parse_json, JavaLines, McpError, McpTransport, TailLines, TransportCore};
use indexmap::IndexMap;
use jllm_base::json;
use std::io::{BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

struct ChildState {
    child: Option<Child>,
    status: Option<i32>,
}

fn exit_code(status: std::process::ExitStatus) -> i32 {
    if let Some(code) = status.code() {
        return code;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = status.signal() {
            return 128 + sig;
        }
    }
    -1
}

fn poll_status(state: &mut ChildState) -> Option<i32> {
    if let Some(code) = state.status {
        return Some(code);
    }
    let child = state.child.as_mut()?;
    match child.try_wait() {
        Ok(Some(status)) => {
            let code = exit_code(status);
            state.status = Some(code);
            Some(code)
        }
        Ok(None) => None,
        Err(_) => {
            state.status = Some(-1);
            Some(-1)
        }
    }
}

/// An MCP server started as a child process, speaking newline-delimited JSON-RPC on stdin / stdout.
pub struct StdioTransport {
    core: Arc<TransportCore>,
    stdin: Mutex<Option<ChildStdin>>,
    child: Arc<Mutex<ChildState>>,
    send_lock: Mutex<()>,
}

impl StdioTransport {
    pub fn new(
        name: &str,
        command: &str,
        args: Vec<String>,
        env: IndexMap<String, String>,
        cwd: Option<String>,
    ) -> Result<Arc<StdioTransport>, McpError> {
        let mut command_line = Vec::new();
        if cfg!(windows) && !command.to_lowercase().ends_with(".exe") {
            // npx, uvx and friends are .cmd scripts there
            command_line.push("cmd".to_string());
            command_line.push("/c".to_string());
        }
        command_line.push(command.to_string());
        command_line.extend(args);
        let mut cmd = Command::new(&command_line[0]);
        cmd.args(&command_line[1..]);
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        cmd.envs(env.iter().map(|(k, v)| (k.as_str(), v.as_str())));
        if let Some(dir) = cwd.as_deref().filter(|d| !is_java_blank(d)) {
            cmd.current_dir(dir);
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| McpError::io(format!("cannot start '{command}': {e}")))?;
        let stdin = child.stdin.take();
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let child_state = Arc::new(Mutex::new(ChildState { child: Some(child), status: None }));
        let last_errors = Arc::new(Mutex::new(TailLines::new()));
        let transport = Arc::new(StdioTransport {
            core: Arc::new(TransportCore::new()),
            stdin: Mutex::new(stdin),
            child: child_state.clone(),
            send_lock: Mutex::new(()),
        });

        if let Some(stdout) = stdout {
            let weak = Arc::downgrade(&transport);
            let core = transport.core.clone();
            let child_state = child_state.clone();
            let last_errors = last_errors.clone();
            let thread_name = format!("mcp-{name}-out");
            let server_name = name.to_string();
            let _ = thread::Builder::new().name(thread_name).spawn(move || {
                let mut lines = JavaLines::new(BufReader::new(stdout));
                while let Ok(Some(line)) = lines.next_line() {
                    if is_java_blank(&line) {
                        continue;
                    }
                    let msg = match parse_json(&line) {
                        Ok(v) => v,
                        Err(_) => {
                            log_buffer::err(format!("[mcp {server_name}] (not JSON-RPC) {line}"));
                            continue;
                        }
                    };
                    if let Some(t) = weak.upgrade() {
                        t.dispatch(msg);
                    }
                }
                let code = loop {
                    let mut st = child_state.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(c) = poll_status(&mut st) {
                        break c;
                    }
                    drop(st);
                    thread::sleep(Duration::from_millis(10));
                };
                let why = last_errors.lock().unwrap_or_else(|e| e.into_inner()).joined();
                let msg = format!(
                    "the server process exited{}{}",
                    if code >= 0 { format!(" with status {code}") } else { String::new() },
                    if why.is_empty() { String::new() } else { format!(": {why}") }
                );
                core.mark_closed(msg);
            });
        }
        if let Some(stderr) = stderr {
            let thread_name = format!("mcp-{name}-err");
            let server_name = name.to_string();
            let _ = thread::Builder::new().name(thread_name).spawn(move || {
                let mut lines = JavaLines::new(BufReader::new(stderr));
                while let Ok(Some(line)) = lines.next_line() {
                    log_buffer::err(format!("[mcp {server_name}] {line}"));
                    if !is_java_blank(&line)
                        && !line.starts_with("npm notice")
                        && !line.starts_with("npm warn")
                    {
                        last_errors
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push(strip_java(&line));
                    }
                }
            });
        }
        Ok(transport)
    }
}

impl McpTransport for StdioTransport {
    fn core(&self) -> &TransportCore {
        &self.core
    }

    fn send(&self, message: &jllm_base::Value, _id: i64) -> Result<(), McpError> {
        let _guard = self.send_lock.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut st = self.child.lock().unwrap_or_else(|e| e.into_inner());
            if poll_status(&mut st).is_some() {
                return Err(McpError::Io("the server process is not running".into()));
            }
        }
        let text = format!("{}\n", json::write(message));
        let mut stdin = self.stdin.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pipe) = stdin.as_mut() else {
            return Err(McpError::Io("stream closed".into()));
        };
        pipe.write_all(text.as_bytes()).map_err(|e| McpError::Io(e.to_string()))?;
        pipe.flush().map_err(|e| McpError::Io(e.to_string()))
    }

    fn close(&self) {
        {
            let mut stdin = self.stdin.lock().unwrap_or_else(|e| e.into_inner());
            // the polite way to ask an MCP stdio server to exit
            drop(stdin.take());
        }
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut exited = false;
        loop {
            {
                let mut st = self.child.lock().unwrap_or_else(|e| e.into_inner());
                if poll_status(&mut st).is_some() {
                    exited = true;
                    break;
                }
            }
            if Instant::now() >= deadline {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        if !exited {
            {
                let mut st = self.child.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(child) = st.child.as_mut() {
                    let _ = child.kill();
                }
            }
            let deadline = Instant::now() + Duration::from_secs(3);
            loop {
                {
                    let mut st = self.child.lock().unwrap_or_else(|e| e.into_inner());
                    if poll_status(&mut st).is_some() {
                        exited = true;
                        break;
                    }
                }
                if Instant::now() >= deadline {
                    break;
                }
                thread::sleep(Duration::from_millis(20));
            }
            if !exited {
                let mut st = self.child.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(child) = st.child.as_mut() {
                    let _ = child.kill();
                }
            }
        }
        self.core.mark_closed("closed");
    }
}

impl Drop for StdioTransport {
    fn drop(&mut self) {
        // Java's close in McpManager.disconnect; tests also rely on dropping the transport ending the child.
        if !self.core.is_closed() {
            self.close();
        }
    }
}
