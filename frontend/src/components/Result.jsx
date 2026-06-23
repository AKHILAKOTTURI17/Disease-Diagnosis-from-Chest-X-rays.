export default function Result({ result }) {
  if (!result) {
    return (
      <div className="glass-card rounded-3xl p-5 md:p-6">
        <h2 className="title-font text-xl font-semibold text-white">Prediction Result</h2>
        <p className="mt-2 text-sm text-slate-400">Run a diagnosis to view prediction and confidence.</p>
      </div>
    );
  }

  const confidencePercent = (result.confidence * 100).toFixed(2);
  const prediction = result.prediction || "Unknown";

  const getTone = () => {
    const styles = {
      Normal: {
        text: "text-emerald-300",
        bar: "bg-emerald-400",
      },
      Pneumonia: {
        text: "text-rose-300",
        bar: "bg-rose-400",
      },
      "Lung Opacity": {
        text: "text-amber-300",
        bar: "bg-amber-400",
      },
      "COVID-19": {
        text: "text-violet-300",
        bar: "bg-violet-400",
      },
      Tuberculosis: {
        text: "text-orange-300",
        bar: "bg-orange-400",
      },
    };

    return styles[prediction] || { text: "text-cyan-300", bar: "bg-cyan-400" };
  };

  const tone = getTone();

  const getReportExplanation = () => {
    const confidence = Number(result.confidence || 0);
    const confidenceBand = confidence >= 0.9 ? "high" : confidence >= 0.7 ? "moderate" : "low";

    if (prediction === "Pneumonia") {
      return `The model indicates features consistent with pneumonia with ${confidenceBand} confidence. Please prioritize clinical correlation and confirm with a qualified radiologist or physician.`;
    }

    if (prediction === "Lung Opacity") {
      return `The model detected lung opacity patterns with ${confidenceBand} confidence. This can be associated with different pulmonary conditions and should be interpreted with clinical context.`;
    }

    if (prediction === "COVID-19") {
      return `The model found radiographic patterns associated with COVID-19 with ${confidenceBand} confidence. Confirmatory clinical and laboratory evaluation is recommended.`;
    }

    if (prediction === "Tuberculosis") {
      return `The model detected patterns suggestive of tuberculosis with ${confidenceBand} confidence. Please confirm using standard TB diagnostic workup and specialist review.`;
    }

    return `The model indicates the X-ray is likely normal with ${confidenceBand} confidence. If symptoms persist, clinical follow-up is still recommended despite a normal AI screening result.`;
  };

  const probabilities = result.class_probabilities || {};
  const sortedProbabilities = Object.entries(probabilities).sort((a, b) => b[1] - a[1]);

  return (
    <div className="glass-card rounded-3xl p-5 md:p-6">
      <h2 className="title-font text-xl font-semibold text-white">Prediction Result</h2>
      <p className="mt-3 text-sm text-slate-300">Diagnosis</p>
      <p className={`title-font text-3xl font-bold ${tone.text}`}>{prediction}</p>

      <p className="mt-4 text-sm text-slate-300">Confidence</p>
      <div className="mt-2 h-3 w-full rounded-full bg-slate-800/80">
        <div
          className={`h-3 rounded-full shadow-lg ${tone.bar}`}
          style={{ width: `${confidencePercent}%` }}
        />
      </div>
      <p className="mt-2 text-sm font-medium text-slate-100">{confidencePercent}%</p>

      {sortedProbabilities.length > 0 && (
        <div className="mt-5 rounded-2xl border border-cyan-100/20 bg-slate-900/40 p-4">
          <p className="text-sm font-medium text-slate-200">Class Probabilities</p>
          <div className="mt-2 space-y-2">
            {sortedProbabilities.map(([label, score]) => (
              <div key={label}>
                <div className="mb-1 flex items-center justify-between text-xs text-slate-300">
                  <span>{label}</span>
                  <span>{(Number(score) * 100).toFixed(2)}%</span>
                </div>
                <div className="h-2.5 w-full rounded-full bg-slate-700/90">
                  <div className="h-2.5 rounded-full bg-gradient-to-r from-cyan-300 to-sky-300" style={{ width: `${Math.max(0, Math.min(100, Number(score) * 100))}%` }} />
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="mt-5 rounded-2xl border border-cyan-100/20 bg-slate-900/45 p-4">
        <p className="text-sm font-medium text-cyan-200">Report Explanation</p>
        <p className="mt-1 text-sm leading-relaxed text-slate-300">{getReportExplanation()}</p>
        <p className="mt-2 text-xs text-slate-400">
          AI output is supportive information only and is not a final medical diagnosis.
        </p>
      </div>
    </div>
  );
}
