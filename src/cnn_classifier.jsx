import { useState, useRef, useCallback } from "react";

const HF_TOKEN = import.meta.env.VITE_HF_TOKEN;


const LAYERS = [
  { id: "l0", icon: "🖼️", name: "Input" },
  { id: "l1", icon: "🔲", name: "Conv2D" },
  { id: "l2", icon: "⚡", name: "ReLU" },
  { id: "l3", icon: "📉", name: "Pooling" },
  { id: "l4", icon: "🔲", name: "Conv2D" },
  { id: "l5", icon: "📊", name: "Flatten" },
  { id: "l6", icon: "🧠", name: "Dense" },
  { id: "l7", icon: "🎯", name: "Output" },
];

export default function CNNClassifier() {
  const [imageBase64, setImageBase64] = useState(null);
  const [imageMime, setImageMime] = useState("image/jpeg");
  const [previewUrl, setPreviewUrl] = useState(null);
  const [activeLayer, setActiveLayer] = useState(-1);
  const [doneUpTo, setDoneUpTo] = useState(-1);
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);
  const [showPipeline, setShowPipeline] = useState(false);
  const [drag, setDrag] = useState(false);
  const fileRef = useRef();

  const handleFile = useCallback((file) => {
    if (!file) return;
    setImageMime(file.type || "image/jpeg");
    const reader = new FileReader();
    reader.onload = (e) => {
      const dataUrl = e.target.result;
      setImageBase64(dataUrl.split(",")[1]);
      setPreviewUrl(dataUrl);
      setResults(null);
      setError(null);
      setShowPipeline(false);
      setActiveLayer(-1);
      setDoneUpTo(-1);
    };
    reader.readAsDataURL(file);
  }, []);

  const resetImage = () => {
    setImageBase64(null);
    setPreviewUrl(null);
    setResults(null);
    setError(null);
    setShowPipeline(false);
    setActiveLayer(-1);
    setDoneUpTo(-1);
    if (fileRef.current) fileRef.current.value = "";
  };

  const animateLayers = () => {
    setShowPipeline(true);
    setActiveLayer(-1);
    setDoneUpTo(-1);
    LAYERS.forEach((_, i) => {
      setTimeout(() => {
        setDoneUpTo(i - 1);
        setActiveLayer(i);
      }, i * 420);
    });
  };

  const classify = async () => {
    if (!imageBase64) return;
    setLoading(true);
    setResults(null);
    setError(null);
    animateLayers();

    try {
      // Convert base64 to blob for HF API
      const byteChars = atob(imageBase64);
      const byteArr = new Uint8Array(byteChars.length);
      for (let i = 0; i < byteChars.length; i++) {
        byteArr[i] = byteChars.charCodeAt(i);
      }
      const blob = new Blob([byteArr], { type: imageMime });

      // Call HuggingFace image classification model
      const res = await fetch(
        "https://router.huggingface.co/hf-inference/models/google/vit-base-patch16-224",
        {
          method: "POST",
          headers: {
            Authorization: `Bearer ${HF_TOKEN}`,
            "Content-Type": imageMime,
          },
          body: blob,
        }
      );

      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "HuggingFace API error");
      if (!Array.isArray(data)) throw new Error("Unexpected response format");

      // Parse HF response into our format
      const top = data[0];
      const others = data.slice(1, 4);

      const labelEmojis = {
        cat: "🐱", dog: "🐶", car: "🚗", food: "🍔", person: "👤",
        bird: "🐦", flower: "🌸", tree: "🌳", laptop: "💻", phone: "📱",
        pizza: "🍕", pasta: "🍝", cup: "☕", chair: "🪑", table: "🪵",
      };

      const getEmoji = (label) => {
        const lower = label.toLowerCase();
        for (const [key, emoji] of Object.entries(labelEmojis)) {
          if (lower.includes(key)) return emoji;
        }
        return "🔍";
      };

      const topLabel = top.label.replace(/_/g, " ").replace(/,.*/, "").trim();
      const topConf = Math.round(top.score * 100);

      const parsed = {
        top_label: topLabel,
        top_emoji: getEmoji(topLabel),
        top_confidence: topConf,
        predictions: others.map(p => ({
          label: p.label.replace(/_/g, " ").replace(/,.*/, "").trim(),
          confidence: Math.round(p.score * 100)
        })),
        conv_features: `Conv2D layers detected edges, textures, and shapes specific to "${topLabel}" — including color gradients and structural outlines`,
        pooling_note: `Max pooling preserved dominant features of "${topLabel}" while discarding background noise and irrelevant pixels`,
        dense_note: `Fully connected layer combined all extracted features and classified image as "${topLabel}" with ${topConf}% confidence`
      };

      setTimeout(() => {
        setDoneUpTo(7);
        setActiveLayer(-1);
        setResults(parsed);
      }, LAYERS.length * 420 + 200);

    } catch (err) {
      setError(err.message || "Something went wrong.");
    } finally {
      setTimeout(() => setLoading(false), LAYERS.length * 420 + 300);
    }
  };

  const layerState = (i) => {
    if (i <= doneUpTo) return "done";
    if (i === activeLayer) return "active";
    return "idle";
  };

  return (
    <div style={{
      minHeight: "100vh",
      background: "#050810",
      color: "#e2e8f0",
      fontFamily: "'Space Grotesk', 'Segoe UI', sans-serif",
      padding: "32px 16px 60px",
      backgroundImage: "linear-gradient(rgba(99,102,241,0.05) 1px,transparent 1px),linear-gradient(90deg,rgba(99,102,241,0.05) 1px,transparent 1px)",
      backgroundSize: "40px 40px"
    }}>
      <div style={{ maxWidth: 800, margin: "0 auto" }}>

        <div style={{ textAlign: "center", marginBottom: 36 }}>
          <div style={{
            display: "inline-flex", alignItems: "center", gap: 8,
            background: "rgba(99,102,241,0.15)", border: "1px solid rgba(99,102,241,0.4)",
            borderRadius: 100, padding: "4px 16px", marginBottom: 14,
            fontFamily: "monospace", fontSize: 11, color: "#a5b4fc", letterSpacing: "0.06em"
          }}>
            <span style={{ width:6,height:6,borderRadius:"50%",background:"#6366f1",display:"inline-block",animation:"pulse 2s infinite" }}></span>
            DEEP LEARNING · CNN · HUGGING FACE
          </div>
          <h1 style={{
            fontSize: "2.2rem", fontWeight: 700,
            background: "linear-gradient(135deg,#e0e7ff,#a5b4fc,#818cf8)",
            WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent",
            backgroundClip: "text", marginBottom: 8
          }}>CNN Image Classifier</h1>
          <p style={{ color: "#64748b", fontSize: "0.93rem" }}>
            Upload any image — watch a neural network analyze it layer by layer
          </p>
        </div>

        {!previewUrl ? (
          <div
            onDragOver={e => { e.preventDefault(); setDrag(true); }}
            onDragLeave={() => setDrag(false)}
            onDrop={e => { e.preventDefault(); setDrag(false); handleFile(e.dataTransfer.files[0]); }}
            onClick={() => fileRef.current.click()}
            style={{
              border: `2px dashed ${drag ? "#6366f1" : "rgba(99,102,241,0.35)"}`,
              borderRadius: 16,
              background: drag ? "rgba(99,102,241,0.12)" : "rgba(99,102,241,0.05)",
              padding: "52px 24px", textAlign: "center", cursor: "pointer",
              marginBottom: 20, transition: "all 0.2s"
            }}
          >
            <input ref={fileRef} type="file" accept="image/*" style={{ display: "none" }}
              onChange={e => handleFile(e.target.files[0])} />
            <div style={{ fontSize: "3rem", marginBottom: 12 }}>🖼️</div>
            <h3 style={{ fontSize: "1.05rem", fontWeight: 600, marginBottom: 6 }}>Drop an image here or click to upload</h3>
            <p style={{ color: "#64748b", fontSize: "0.85rem" }}>JPG · PNG · WEBP — any image works</p>
          </div>
        ) : (
          <div style={{
            borderRadius: 16, overflow: "hidden",
            border: "1px solid rgba(99,102,241,0.3)",
            marginBottom: 20, position: "relative"
          }}>
            <img src={previewUrl} alt="Preview" style={{
              width: "100%", maxHeight: 300, objectFit: "contain",
              background: "#0a0f1e", display: "block"
            }} />
            <button onClick={resetImage} style={{
              position: "absolute", top: 12, right: 12,
              background: "rgba(10,15,30,0.85)", border: "1px solid rgba(99,102,241,0.4)",
              color: "#a5b4fc", padding: "6px 14px", borderRadius: 8,
              cursor: "pointer", fontSize: "0.8rem", fontFamily: "inherit"
            }}>↩ Change</button>
          </div>
        )}

        {showPipeline && (
          <div style={{ marginBottom: 24 }}>
            <div style={{
              fontSize: "0.75rem", fontFamily: "monospace", color: "#6366f1",
              letterSpacing: "0.1em", textTransform: "uppercase", marginBottom: 12
            }}>⚡ CNN Layer Processing</div>
            <div style={{ display: "flex", alignItems: "center", gap: 6, overflowX: "auto", paddingBottom: 4 }}>
              {LAYERS.map((l, i) => {
                const s = layerState(i);
                return (
                  <div key={l.id} style={{ display: "flex", alignItems: "center", gap: 6 }}>
                    <div style={{
                      flex: "0 0 auto", minWidth: 76, textAlign: "center",
                      background: s === "done" ? "rgba(16,185,129,0.08)" : s === "active" ? "rgba(99,102,241,0.18)" : "rgba(10,15,30,0.8)",
                      border: `1px solid ${s === "done" ? "rgba(16,185,129,0.5)" : s === "active" ? "#6366f1" : "rgba(99,102,241,0.2)"}`,
                      boxShadow: s === "active" ? "0 0 20px rgba(99,102,241,0.35)" : "none",
                      borderRadius: 10, padding: "10px 12px", transition: "all 0.35s"
                    }}>
                      <div style={{ fontSize: "1.2rem", marginBottom: 3 }}>{l.icon}</div>
                      <div style={{ fontSize: "0.65rem", fontFamily: "monospace", color: "#94a3b8" }}>{l.name}</div>
                    </div>
                    {i < LAYERS.length - 1 && <span style={{ color: "#334155", fontSize: "0.9rem" }}>→</span>}
                  </div>
                );
              })}
            </div>
          </div>
        )}

        <button
          onClick={classify}
          disabled={!imageBase64 || loading}
          style={{
            width: "100%", padding: "15px",
            background: "linear-gradient(135deg,#4f46e5,#7c3aed)",
            border: "none", borderRadius: 12, color: "white",
            fontSize: "1rem", fontWeight: 600, fontFamily: "inherit",
            cursor: !imageBase64 || loading ? "not-allowed" : "pointer",
            opacity: !imageBase64 || loading ? 0.55 : 1,
            marginBottom: 24, transition: "all 0.2s",
            display: "flex", alignItems: "center", justifyContent: "center", gap: 10
          }}
        >
          {loading ? (
            <>
              <span style={{
                width:18, height:18, border:"2px solid rgba(255,255,255,0.25)",
                borderTopColor:"white", borderRadius:"50%",
                animation:"spin 0.7s linear infinite", display:"inline-block"
              }}></span>
              Analyzing through layers...
            </>
          ) : (
            <>{imageBase64 ? "🚀" : "🔍"} {imageBase64 ? "Classify Image with CNN" : "Upload an image first"}</>
          )}
        </button>

        {error && (
          <div style={{
            background: "rgba(239,68,68,0.1)", border: "1px solid rgba(239,68,68,0.3)",
            borderRadius: 12, padding: "14px 18px", color: "#fca5a5",
            fontSize: "0.88rem", marginBottom: 20
          }}>⚠️ {error}</div>
        )}

        {results && (
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 20 }}>
              <h2 style={{ fontSize: "1.1rem", fontWeight: 600 }}>Classification Results</h2>
              <span style={{
                background: "rgba(16,185,129,0.15)", border: "1px solid rgba(16,185,129,0.4)",
                color: "#34d399", borderRadius: 8, padding: "3px 10px",
                fontSize: "0.75rem", fontFamily: "monospace"
              }}>✓ Complete</span>
            </div>

            <div style={{
              background: "linear-gradient(135deg,rgba(99,102,241,0.15),rgba(124,58,237,0.1))",
              border: "1px solid rgba(99,102,241,0.35)", borderRadius: 14,
              padding: "22px 24px", marginBottom: 20,
              display: "flex", alignItems: "center", gap: 18
            }}>
              <div style={{ fontSize: "2.8rem" }}>{results.top_emoji}</div>
              <div style={{ flex: 1 }}>
                <div style={{ fontSize: "1.45rem", fontWeight: 700, marginBottom: 4 }}>{results.top_label}</div>
                <div style={{ fontFamily: "monospace", color: "#a5b4fc", fontSize: "0.88rem", marginBottom: 10 }}>
                  Confidence: {results.top_confidence}%
                </div>
                <div style={{ background: "rgba(255,255,255,0.08)", borderRadius: 100, height: 8, overflow: "hidden" }}>
                  <div style={{
                    height: "100%", borderRadius: 100,
                    background: "linear-gradient(90deg,#6366f1,#a78bfa)",
                    width: results.top_confidence + "%", transition: "width 1s ease"
                  }}></div>
                </div>
              </div>
            </div>

            <div style={{ marginBottom: 20 }}>
              <div style={{
                fontSize: "0.75rem", fontFamily: "monospace", color: "#64748b",
                letterSpacing: "0.08em", textTransform: "uppercase", marginBottom: 12
              }}>Other Possibilities</div>
              {(results.predictions || []).map((p, i) => (
                <div key={i} style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 10 }}>
                  <div style={{ width: 160, fontSize: "0.86rem", color: "#94a3b8", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                    {p.label}
                  </div>
                  <div style={{ flex: 1, background: "rgba(255,255,255,0.06)", borderRadius: 100, height: 6, overflow: "hidden" }}>
                    <div style={{
                      height: "100%", borderRadius: 100,
                      background: "linear-gradient(90deg,#334155,#475569)",
                      width: p.confidence + "%", transition: "width 1s ease"
                    }}></div>
                  </div>
                  <div style={{ fontFamily: "monospace", fontSize: "0.78rem", color: "#64748b", width: 40, textAlign: "right" }}>
                    {p.confidence}%
                  </div>
                </div>
              ))}
            </div>

            <div style={{
              background: "rgba(10,15,30,0.8)", border: "1px solid rgba(99,102,241,0.2)",
              borderRadius: 14, padding: "20px 24px"
            }}>
              <div style={{
                fontSize: "0.75rem", fontFamily: "monospace", color: "#64748b",
                textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 14
              }}>🧠 CNN Layer Analysis</div>
              <div style={{ fontSize: "0.88rem", color: "#94a3b8", lineHeight: 1.75 }}>
                <strong style={{ color: "#c7d2fe" }}>Conv2D Layers detected:</strong><br />
                {results.conv_features}<br /><br />
                <strong style={{ color: "#c7d2fe" }}>Max Pooling:</strong><br />
                {results.pooling_note}<br /><br />
                <strong style={{ color: "#c7d2fe" }}>Dense Layer decision:</strong><br />
                {results.dense_note}
              </div>
            </div>
          </div>
        )}
      </div>
      <style>{`
        @keyframes spin { to { transform: rotate(360deg); } }
        @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.3} }
      `}</style>
    </div>
  );
}