import { useEffect, useRef, useState } from "react";
import "./ProctoringTest.css";

const API_URL =
  import.meta.env.VITE_PROCTORING_API_URL || "http://127.0.0.1:8001";

type Analysis = {
  status?: string;
  message?: string;
  face_count?: number;
  head_pose?: {
    pitch_deg?: number;
    yaw_deg?: number;
    roll_deg?: number;
  };
  gaze?: {
    pitch_deg?: number;
    yaw_deg?: number;
  };
  baseline?: Record<string, number>;
  evidence?: string[];
  session_id?: string;
  timestamp_ms?: number;
  warning?: string;
  [key: string]: any;
};

type EventItem = {
  id: number;
  time: string;
  status: string;
  message: string;
};

export default function ProctoringTest() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const busyRef = useRef(false);
  const eventIdRef = useRef(0);

  const [running, setRunning] = useState(false);
  const [cameraReady, setCameraReady] = useState(false);
  const [result, setResult] = useState<Analysis | null>(null);
  const [events, setEvents] = useState<EventItem[]>([]);
  const [error, setError] = useState("");
  const [connected, setConnected] = useState(false);
  const [sessionId] = useState(
    () => `session-${Date.now()}`
  );
  const [frameCount, setFrameCount] = useState(0);

  const status = result?.status || "WAITING";
  const evidence = result?.evidence || [];
  const head = result?.head_pose || {};
  const gaze = result?.gaze || {};
  const baseline = result?.baseline || {};

  function addEvent(status: string, message: string) {
    const item: EventItem = {
      id: ++eventIdRef.current,
      time: new Date().toLocaleTimeString(),
      status,
      message,
    };

    setEvents(previous => [item, ...previous].slice(0, 30));
  }

  async function startCamera() {
    try {
      setError("");

      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 },
        audio: false,
      });

      streamRef.current = stream;

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }

      setCameraReady(true);
      setRunning(true);
      addEvent("INFO", "Webcam monitoring started");
    } catch (err) {
      setError(`Camera error: ${String(err)}`);
    }
  }

  function stopCamera() {
    streamRef.current?.getTracks().forEach(track => track.stop());
    streamRef.current = null;

    setCameraReady(false);
    setRunning(false);

    addEvent("INFO", "Webcam monitoring stopped");
  }

  async function resetSession() {
    try {
      const response = await fetch(
        `${API_URL}/api/v1/sessions/${sessionId}/reset`,
        { method: "POST" }
      );

      if (!response.ok) {
        throw new Error("Could not reset session");
      }

      setResult(null);
      setEvents([]);
      setFrameCount(0);
      setError("");

      addEvent("INFO", "Session reset successfully");
    } catch (err) {
      setError(String(err));
    }
  }

  useEffect(() => {
    let cancelled = false;

    fetch(`${API_URL}/health`)
      .then(response => {
        if (!response.ok) throw new Error("Backend unavailable");
        return response.json();
      })
      .then(() => {
        if (!cancelled) setConnected(true);
      })
      .catch(() => {
        if (!cancelled) setConnected(false);
      });

    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!running) return;

    let cancelled = false;

    async function sendFrame() {
      if (busyRef.current) return;

      const video = videoRef.current;
      const canvas = canvasRef.current;

      if (!video || !canvas || video.readyState < 2) return;

      busyRef.current = true;

      try {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;

        const context = canvas.getContext("2d");
        if (!context) return;

        context.drawImage(video, 0, 0, canvas.width, canvas.height);

        const blob = await new Promise<Blob | null>(resolve => {
          canvas.toBlob(resolve, "image/jpeg", 0.8);
        });

        if (!blob || cancelled) return;

        const formData = new FormData();
        formData.append("file", blob, "frame.jpg");

        const response = await fetch(
          `${API_URL}/api/v1/analyze/frame?session_id=${encodeURIComponent(sessionId)}`,
          {
            method: "POST",
            body: formData,
          }
        );

        if (!response.ok) {
          const errorData = await response.json();
          throw new Error(errorData.detail || "Frame analysis failed");
        }

        const data: Analysis = await response.json();

        if (!cancelled) {
          setResult(data);
          setConnected(true);
          setError("");
          setFrameCount(count => count + 1);

          const newStatus = data.status || "UNKNOWN";

          if (newStatus !== "NORMAL" && newStatus !== "CALIBRATING") {
            addEvent(
              newStatus,
              data.message || "Attention deviation detected"
            );
          }
        }
      } catch (err) {
        if (!cancelled) {
          setConnected(false);
          setError(String(err));
        }
      } finally {
        busyRef.current = false;
      }
    }

    const interval = window.setInterval(sendFrame, 1000);
    sendFrame();

    return () => {
      cancelled = true;
      window.clearInterval(interval);
    };
  }, [running, sessionId]);

  useEffect(() => {
    return () => {
      streamRef.current?.getTracks().forEach(track => track.stop());
    };
  }, []);

  function statusClass(value: string) {
    if (value === "NORMAL") return "normal";
    if (value === "DISTRACTED") return "distracted";
    if (value === "REVIEW_REQUIRED") return "review";
    if (value === "CALIBRATING") return "calibrating";
    return "waiting";
  }

  function metric(value?: number) {
    return typeof value === "number" ? `${value.toFixed(2)}°` : "—";
  }

    const alerts = events.filter(
    e => e.status === "DISTRACTED" || e.status === "REVIEW_REQUIRED"
  ).length;

  return (
    <div className="dashboard">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">AI</div>
          <div>
            <strong>ProctorAI</strong>
            <span>INTELLIGENT MONITORING</span>
          </div>
        </div>

        <div className="side-label">WORKSPACE</div>
        <div className="nav-item active">◫ <span>Live Dashboard</span></div>
        <div className="nav-item">◷ <span>Session Analytics</span></div>
        <div className="nav-item">▤ <span>Event History</span></div>

        <div className="sidebar-bottom">
          <div className="backend-card">
            <span className={`connection-dot ${connected ? "online" : ""}`} />
            <div>
              <strong>API Connection</strong>
              <small>{connected ? "Connected" : "Disconnected"}</small>
            </div>
          </div>
          <p>AI Proctoring System · v1.0</p>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div>
            <div className="breadcrumb">Workspace / Live Monitoring</div>
            <h1>Proctoring Dashboard</h1>
            <p>Monitor attention and behavioral signals in real time.</p>
          </div>

          <div className="topbar-right">
            <span className={`connection-pill ${connected ? "online" : ""}`}>
              <span className="connection-dot" />
              {connected ? "Backend online" : "Backend offline"}
            </span>
            <div className="avatar">AI</div>
          </div>
        </header>

        <section className="session-banner">
          <div>
            <span className="session-label">CURRENT SESSION</span>
            <h3>Live Examination Monitoring</h3>
            <p>{sessionId}</p>
          </div>
          <div className="session-actions">
            <button className="button-secondary" onClick={resetSession}>
              ↻ Reset session
            </button>
            {!running ? (
              <button
                className="button-primary"
                onClick={startCamera}
                disabled={!connected}
              >
                ▶ Start monitoring
              </button>
            ) : (
              <button className="button-danger" onClick={stopCamera}>
                ■ Stop monitoring
              </button>
            )}
          </div>
        </section>

        {error && <div className="error-banner">{error}</div>}

        <section className="stats-grid">
          <div className="stat-card">
            <span className="stat-title">CURRENT STATUS</span>
            <div className="stat-status">
              <span className={`status-indicator ${statusClass(status)}`} />
              <strong>{status.replaceAll("_", " ")}</strong>
            </div>
            <small>Latest engine classification</small>
          </div>

          <div className="stat-card">
            <span className="stat-title">FACES DETECTED</span>
            <strong className="stat-number">{result?.face_count ?? "—"}</strong>
            <small>Current frame</small>
          </div>

          <div className="stat-card">
            <span className="stat-title">FRAMES ANALYZED</span>
            <strong className="stat-number">{frameCount}</strong>
            <small>During this browser session</small>
          </div>

          <div className="stat-card">
            <span className="stat-title">REVIEW EVENTS</span>
            <strong className="stat-number">{alerts}</strong>
            <small>Recorded non-normal results</small>
          </div>
        </section>

        <section className="content-grid">
          <div className="panel camera-panel">
            <div className="panel-header">
              <div>
                <h2>Live Camera Feed</h2>
                <p>Real-time webcam observation</p>
              </div>
              <span className={`live-tag ${running ? "active" : ""}`}>
                <span /> {running ? "LIVE" : "OFFLINE"}
              </span>
            </div>

            <div className="camera-container">
              <video
                ref={videoRef}
                autoPlay
                muted
                playsInline
                className={cameraReady ? "camera-video" : "camera-video hidden"}
              />
              {!cameraReady && (
                <div className="camera-placeholder">
                  <div className="camera-placeholder-icon">◉</div>
                  <strong>Camera is not active</strong>
                  <span>Start monitoring to activate webcam analysis.</span>
                </div>
              )}
              <div className="camera-overlay">
                <span>CAM 01</span>
                <span>{running ? "● RECORDING" : "STANDBY"}</span>
              </div>
            </div>

            <canvas ref={canvasRef} className="hidden" />

            <div className="camera-footer">
              <span>Resolution: 640 × 480</span>
              <span>Analysis interval: 1 second</span>
            </div>
          </div>

          <div className="panel attention-panel">
            <div className="panel-header">
              <div>
                <h2>Attention Analysis</h2>
                <p>Latest vision model measurements</p>
              </div>
              <span className="subtle-tag">LIVE DATA</span>
            </div>

            <div className={`attention-result ${statusClass(status)}`}>
              <span className="attention-dot" />
              <div>
                <strong>{status.replaceAll("_", " ")}</strong>
                <p>{result?.message || "Waiting for the first analysis..."}</p>
              </div>
            </div>

            <div className="measurement-section">
              <h3>HEAD POSE</h3>
              <div className="measurement-grid">
                <div className="measurement">
                  <span>Pitch</span>
                  <strong>{metric(head.pitch_deg)}</strong>
                </div>
                <div className="measurement">
                  <span>Yaw</span>
                  <strong>{metric(head.yaw_deg)}</strong>
                </div>
                <div className="measurement">
                  <span>Roll</span>
                  <strong>{metric(head.roll_deg)}</strong>
                </div>
              </div>
            </div>

            <div className="measurement-section">
              <h3>GAZE ESTIMATION</h3>
              <div className="measurement-grid">
                <div className="measurement">
                  <span>Gaze pitch</span>
                  <strong>{metric(gaze.pitch_deg)}</strong>
                </div>
                <div className="measurement">
                  <span>Gaze yaw</span>
                  <strong>{metric(gaze.yaw_deg)}</strong>
                </div>
              </div>
            </div>
          </div>
        </section>

        <section className="content-grid lower-grid">
          <div className="panel">
            <div className="panel-header">
              <div>
                <h2>Detection Evidence</h2>
                <p>Signals returned by the decision engine</p>
              </div>
            </div>

            {evidence.length > 0 ? (
              <div className="evidence-list">
                {evidence.map((item, index) => (
                  <div className="evidence-item" key={`${item}-${index}`}>
                    <span className="evidence-icon">!</span>
                    <span>{item}</span>
                  </div>
                ))}
              </div>
            ) : (
              <div className="empty-state">
                No evidence reported in the latest frame.
              </div>
            )}

            <div className="measurement-section baseline-section">
              <h3>CALIBRATION BASELINE</h3>
              <div className="baseline-grid">
                {Object.entries(baseline).map(([key, value]) => (
                  <div className="baseline-item" key={key}>
                    <span>{key.replaceAll("_", " ")}</span>
                    <strong>{metric(value)}</strong>
                  </div>
                ))}
                {Object.keys(baseline).length === 0 && (
                  <span className="empty-state">Baseline not available yet.</span>
                )}
              </div>
            </div>
          </div>

          <div className="panel">
            <div className="panel-header">
              <div>
                <h2>Event Timeline</h2>
                <p>Recent monitoring events</p>
              </div>
              <span className="subtle-tag">{events.length} EVENTS</span>
            </div>

            {events.length > 0 ? (
              <div className="timeline">
                {events.map(event => (
                  <div className="timeline-item" key={event.id}>
                    <span className={`timeline-dot ${statusClass(event.status)}`} />
                    <div>
                      <div className="timeline-heading">
                        <strong>{event.status.replaceAll("_", " ")}</strong>
                        <time>{event.time}</time>
                      </div>
                      <p>{event.message}</p>
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div className="empty-state">
                Events will appear here as the session progresses.
              </div>
            )}
          </div>
        </section>

        <footer className="dashboard-footer">
          <span>ProctorAI · Intelligent Examination Monitoring</span>
          <span>Decision-support output only. Results do not prove cheating.</span>
        </footer>
      </main>
    </div>
  );
}
