import { useMemo, useState } from "react";
import axios from "axios";
import Upload from "./components/Upload";
import Result from "./components/Result";
import Heatmap from "./components/Heatmap";

const API_BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

export default function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [result, setResult] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState("");
  const [history, setHistory] = useState([]);

  const heatmapUrl = useMemo(() => {
    if (!result?.heatmap_url) return "";
    return `${API_BASE_URL}${result.heatmap_url}`;
  }, [result]);

  const handleFileSelect = (file) => {
    setError("");
    setResult(null);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handlePredict = async () => {
    if (!selectedFile) {
      setError("Please upload a chest X-ray image first.");
      return;
    }

    setIsLoading(true);
    setError("");

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      const response = await axios.post(`${API_BASE_URL}/predict`, formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });

      setResult(response.data);
      setHistory((prev) => [
        {
          id: crypto.randomUUID(),
          time: new Date().toLocaleString(),
          prediction: response.data.prediction,
          confidence: response.data.confidence,
        },
        ...prev,
      ]);
    } catch (err) {
      const detail = err?.response?.data?.detail || "Prediction failed. Please try again.";
      setError(detail);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="relative min-h-screen overflow-hidden text-slate-100">
      <div className="pointer-events-none absolute -left-12 top-12 h-52 w-52 rounded-full bg-cyan-300/20 blur-3xl" />
      <div className="pointer-events-none absolute -right-16 top-40 h-64 w-64 rounded-full bg-sky-300/10 blur-3xl" />

      <div className="mx-auto flex w-full max-w-7xl flex-col gap-8 px-4 py-8 md:px-6 md:py-10">
        <header className="fade-slide glass-card relative overflow-hidden rounded-3xl px-5 py-7 text-left md:px-8 md:py-9">
          <div className="absolute -right-10 -top-10 h-36 w-36 rounded-full border border-cyan-200/25" />
          <div className="absolute right-20 top-6 h-2 w-2 rounded-full bg-cyan-200/70" />

          <p className="mb-3 inline-flex rounded-full border border-cyan-200/30 bg-cyan-400/10 px-3 py-1 text-[11px] font-semibold uppercase tracking-[0.2em] text-cyan-100">
            AI Radiology Assistant
          </p>
          <h1 className="title-font max-w-4xl text-3xl font-bold leading-tight text-white md:text-5xl">
            Chest X-ray Diagnostics with Explainable AI Insights
          </h1>
          <p className="mt-4 max-w-3xl text-sm leading-relaxed text-slate-300 md:text-base">
            Upload an X-ray to screen for <span className="font-semibold text-emerald-300">Normal</span>, <span className="font-semibold text-rose-300">Pneumonia</span>, <span className="font-semibold text-amber-300">Lung Opacity</span>, <span className="font-semibold text-sky-300">COVID-19</span>, and other trained classes. The system returns confidence scores with Grad-CAM attention overlays for interpretable review.
          </p>
        </header>

        <main className="grid gap-6 lg:grid-cols-[minmax(0,1.05fr)_minmax(0,0.95fr)]">
          <section className="fade-slide-delayed glass-card rounded-3xl p-5 md:p-6">
            <Upload onFileSelect={handleFileSelect} previewUrl={previewUrl} />

            <button
              onClick={handlePredict}
              disabled={isLoading}
              className="mt-5 w-full rounded-2xl bg-gradient-to-r from-cyan-300 via-emerald-300 to-cyan-200 px-4 py-3.5 font-semibold text-slate-900 shadow-lg shadow-cyan-400/20 transition duration-200 hover:scale-[1.01] hover:shadow-cyan-300/30 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {isLoading ? "Analyzing..." : "Run Diagnosis"}
            </button>

            {isLoading && (
              <div className="mt-4 flex items-center justify-center gap-3 text-sm text-cyan-200">
                <div className="h-5 w-5 animate-spin rounded-full border-2 border-cyan-300 border-t-transparent" />
                Processing X-ray and generating Grad-CAM...
              </div>
            )}

            {error && <div className="mt-4 rounded-xl border border-rose-300/40 bg-rose-500/10 p-3 text-sm text-rose-200">{error}</div>}
          </section>

          <section className="fade-slide-delayed space-y-6">
            <Result result={result} />
            <Heatmap heatmapUrl={heatmapUrl} />
          </section>
        </main>

        <section className="glass-card fade-slide-delayed rounded-3xl p-5 md:p-6">
          <h2 className="title-font text-xl font-semibold text-white">Prediction History</h2>
          {history.length === 0 ? (
            <p className="mt-2 text-sm text-slate-400">No predictions yet.</p>
          ) : (
            <div className="mt-3 overflow-x-auto">
              <table className="min-w-full text-left text-sm">
                <thead className="text-cyan-100/90">
                  <tr>
                    <th className="py-2 pr-4">Time</th>
                    <th className="py-2 pr-4">Prediction</th>
                    <th className="py-2">Confidence</th>
                  </tr>
                </thead>
                <tbody className="text-slate-200">
                  {history.map((item) => (
                    <tr key={item.id} className="border-t border-cyan-100/10">
                      <td className="py-2 pr-4">{item.time}</td>
                      <td className="py-2 pr-4">{item.prediction}</td>
                      <td className="py-2">{(item.confidence * 100).toFixed(2)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
