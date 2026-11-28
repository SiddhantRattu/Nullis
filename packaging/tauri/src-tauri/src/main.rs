#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::net::TcpStream;
use std::process::{Child, Command};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};
use tauri::Manager;

struct SidecarState(Mutex<Option<Child>>);

fn wait_for_backend(addr: &str, timeout: Duration) -> bool {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if TcpStream::connect(addr).is_ok() {
            return true;
        }
        thread::sleep(Duration::from_millis(150));
    }
    false
}

fn spawn_backend_sidecar() -> Option<Child> {
    if TcpStream::connect("127.0.0.1:8420").is_ok() {
        return None;
    }

    let candidate_cmds = [
        ("nullis-server.exe", vec!["serve", "--host", "127.0.0.1", "--port", "8420"]),
        ("python", vec!["-m", "rag_agent", "serve", "--host", "127.0.0.1", "--port", "8420"]),
    ];

    for (bin, args) in candidate_cmds {
        if let Ok(child) = Command::new(bin).args(args).spawn() {
            let _ = wait_for_backend("127.0.0.1:8420", Duration::from_secs(15));
            return Some(child);
        }
    }
    None
}

fn main() {
    let child = spawn_backend_sidecar();

    tauri::Builder::default()
        .manage(SidecarState(Mutex::new(child)))
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::Destroyed = event {
                let state = window.state::<SidecarState>();
                if let Ok(mut guard) = state.0.lock() {
                    if let Some(mut proc) = guard.take() {
                        let _ = proc.kill();
                    }
                }
            }
        })
        .run(tauri::generate_context!())
        .expect("error while running Nullis Tauri shell");
}
