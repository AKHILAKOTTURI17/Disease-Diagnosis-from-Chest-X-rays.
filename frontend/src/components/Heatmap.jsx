export default function Heatmap({ heatmapUrl }) {
  return (
    <div className="glass-card rounded-3xl p-5 md:p-6">
      <h2 className="title-font text-xl font-semibold text-white">Grad-CAM Heatmap</h2>
      {!heatmapUrl ? (
        <p className="mt-2 text-sm text-slate-400">Heatmap visualization appears after diagnosis is completed.</p>
      ) : (
        <img
          src={heatmapUrl}
          alt="Grad-CAM heatmap"
          className="mt-3 w-full rounded-2xl border border-cyan-100/20 object-cover"
        />
      )}
    </div>
  );
}
