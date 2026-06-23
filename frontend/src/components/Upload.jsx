import { useRef, useState } from "react";

export default function Upload({ onFileSelect, previewUrl }) {
  const [isDragging, setIsDragging] = useState(false);
  const inputRef = useRef(null);

  const handleFile = (file) => {
    if (!file) return;
    if (!file.type.startsWith("image/")) return;
    onFileSelect(file);
  };

  return (
    <div>
      <h2 className="title-font mb-3 text-2xl font-semibold text-white">Upload Chest X-ray</h2>
      <p className="mb-4 text-sm text-slate-300">Use a frontal chest X-ray image in JPG or PNG format for best results.</p>

      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragging(false);
          handleFile(e.dataTransfer.files?.[0]);
        }}
        onClick={() => inputRef.current?.click()}
        className={`cursor-pointer rounded-2xl border-2 border-dashed p-8 text-center transition ${
          isDragging
            ? "border-cyan-200 bg-cyan-400/15"
            : "border-cyan-100/30 bg-slate-900/35 hover:border-cyan-200/70 hover:bg-slate-900/55"
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          className="hidden"
          onChange={(e) => handleFile(e.target.files?.[0])}
        />

        <p className="text-sm text-slate-200">Drag and drop your X-ray image here, or click to browse files.</p>
      </div>

      {previewUrl && (
        <div className="mt-5 rounded-2xl border border-cyan-100/20 bg-slate-900/35 p-3">
          <p className="mb-2 text-sm text-cyan-100">Uploaded Image</p>
          <img src={previewUrl} alt="Uploaded X-ray" className="w-full rounded-xl border border-cyan-100/20 object-cover" />
        </div>
      )}
    </div>
  );
}
