import { useEffect, useRef, useState } from "react";

const API_URL = "http://127.0.0.1:8000";

export default function ProctoringTest() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState("");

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

      setRunning(true);
    } catch (err) {
      setError(String(err));
    }
  }

  function stopCamera() {
    streamRef.current?.getTracks().forEach(track => track.stop());
    streamRef.current = null;
    setRunning(false);
  }

  useEffect(() => {
    if (!running) return;

    let cancelled = false;
    let busy = false;

    async function sendFrame() {
      if (busy) return;

      const video = videoRef.current;
      const canvas = canvasRef.current;

      if (!video || !canvas || video.readyState < 2) return;

      busy = true;

      try {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;

        const context = canvas.getContext("2d");
        if (!context) return;

        context.drawImage(video, 0, 0, canvas.width, canvas.height);

        const blob = await new Promise<Blob | null>(resolve =>
          canvas.toBlob(resolve, "image/jpeg", 0.8)
        );

        if (!blob || cancelled) return;

        const formData = new FormData();
        formData.append("file", blob, "frame.jpg");

        const response = await fetch(
          `${API_URL}/api/v1/analyze/frame?session_id=react-test-session`,
          { method: "POST", body: formData }
        );

        const data = await response.json();

        if (!response.ok) {
          throw new Error(data.detail || "Analysis failed");
        }

        if (!cancelled) {
          setResult(data);
          setError("");
        }
      } catch (err) {
        if (!cancelled) setError(String(err));
      } finally {
        busy = false;
      }
    }

    const interval = window.setInterval(sendFrame, 1000);

    return () => {
      cancelled = true;
      window.clearInterval(interval);
    };
  }, [running]);

  useEffect(() => {
    return () => {
      streamRef.current?.getTracks().forEach(track => track.stop());
    };
  }, []);

  return (
    <main style={{
      maxWidth: 900,
      margin: "40px auto",
      padding: 24,
      fontFamily: "Arial"
    }}>
      <h1>AI Proctoring System</h1>
      <p>Real-time webcam monitoring and behavior analysis</p>

      <video
        ref={videoRef}
        autoPlay
        muted
        playsInline
        style={{
          width: "100%",
          maxWidth: 640,
          background: "#111",
          borderRadius: 12
        }}
      />

      <canvas ref={canvasRef} style={{ display: "none" }} />

      <div style={{ marginTop: 20, display: "flex", gap: 12 }}>
        <button onClick={startCamera} disabled={running}>
          Start monitoring
        </button>
        <button onClick={stopCamera} disabled={!running}>
          Stop monitoring
        </button>
      </div>

      {error && <p style={{ color: "red" }}>{error}</p>}

      <h2>Analysis results</h2>

      <pre style={{
        background: "#f1f1f1",
        color: "#222",
        padding: 20,
        borderRadius: 10,
        overflowX: "auto"
      }}>
        {result ? JSON.stringify(result, null, 2) : "Waiting for analysis..."}
      </pre>
    </main>
  );
}
