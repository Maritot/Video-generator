import React, { useState, useEffect } from "react";
import {
  fetchHardware,
  planStoryBible,
  startGeneration,
  fetchProjects,
  HardwareInfo,
  ProductionBible,
  Project,
  cancelJob,
} from "./api";
import { HardwareBadge } from "./components/HardwareBadge";
import { BibleStoryboard } from "./components/BibleStoryboard";
import { CharacterReferenceViewer } from "./components/CharacterReferenceViewer";
import { QAReportModal } from "./components/QAReportModal";
import {
  Sparkles,
  Play,
  Film,
  Download,
  ShieldCheck,
  History,
  RotateCcw,
  Sliders,
  CheckCircle,
  XCircle,
  Clock,
} from "lucide-react";

export function App() {
  const [hw, setHw] = useState<HardwareInfo | null>(null);
  const [prompt, setPrompt] = useState("A tiny mouse wearing a cobalt scarf finds an ancient glowing silver acorn in a dark mossy forest.");
  const [visualStyle, setVisualStyle] = useState("3d_pixar");
  const [duration, setDuration] = useState(30);
  const [mode, setMode] = useState("cinematic_stills");

  const [planning, setPlanning] = useState(false);
  const [bible, setBible] = useState<ProductionBible | null>(null);

  const [generating, setGenerating] = useState(false);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [activeProjectId, setActiveProjectId] = useState<string | null>(null);
  const [progressStage, setProgressStage] = useState("");
  const [progressValue, setProgressValue] = useState(0);

  const [projects, setProjects] = useState<Project[]>([]);
  const [selectedProject, setSelectedProject] = useState<Project | null>(null);
  const [showQAReport, setShowQAReport] = useState(false);

  useEffect(() => {
    fetchHardware().then(setHw).catch(console.error);
    loadProjects();
  }, []);

  const loadProjects = async () => {
    try {
      const list = await fetchProjects();
      setProjects(list);
      if (list.length > 0 && !selectedProject) {
        setSelectedProject(list[0]);
      }
    } catch (e) {
      console.error(e);
    }
  };

  const handlePlanBible = async () => {
    setPlanning(true);
    try {
      const b = await planStoryBible(prompt, visualStyle, duration);
      setBible(b);
    } catch (e: any) {
      alert(`Story planning failed: ${e.message}`);
    } finally {
      setPlanning(false);
    }
  };

  const handleGenerate = async () => {
    if (!bible) return;
    setGenerating(true);
    setProgressValue(0.05);
    setProgressStage("Queuing job...");

    try {
      const { job_id, project_id } = await startGeneration(bible, mode);
      setActiveJobId(job_id);
      setActiveProjectId(project_id);

      // Connect to Server-Sent Events (SSE)
      const eventSource = new EventSource(`/api/jobs/${job_id}/events`);

      eventSource.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          setProgressStage(data.message);
          setProgressValue(data.progress);

          if (data.stage === "completed" || data.stage === "failed" || data.stage === "cancelled") {
            eventSource.close();
            setGenerating(false);
            loadProjects();
            if (data.data) {
              setSelectedProject(data.data);
            }
          }
        } catch (err) {
          console.error("SSE parse error", err);
        }
      };

      eventSource.onerror = () => {
        eventSource.close();
        setGenerating(false);
        loadProjects();
      };
    } catch (e: any) {
      alert(`Generation failed: ${e.message}`);
      setGenerating(false);
    }
  };

  const handleCancel = async () => {
    if (!activeJobId) return;
    await cancelJob(activeJobId);
    setGenerating(false);
    setProgressStage("Cancelled by user.");
  };

  return (
    <div className="min-h-screen bg-black text-zinc-100 flex flex-col font-sans">
      {/* Top Navbar */}
      <header className="border-b border-zinc-800 bg-zinc-950/80 backdrop-blur sticky top-0 z-40 px-6 py-3.5 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-xl bg-gradient-to-tr from-indigo-600 to-amber-500 flex items-center justify-center shadow-lg shadow-indigo-500/20">
            <Film className="w-4 h-4 text-white" />
          </div>
          <div>
            <h1 className="text-base font-bold text-white tracking-tight flex items-center gap-2">
              StoryForge
              <span className="text-[10px] font-semibold bg-indigo-950 text-indigo-300 border border-indigo-800 px-2 py-0.5 rounded-full">
                Generative Studio
              </span>
            </h1>
          </div>
        </div>

        <HardwareBadge hw={hw} />
      </header>

      {/* Main Studio Area */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-6 grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Left Column: Creator Studio & Storyboard (7 cols) */}
        <div className="lg:col-span-7 space-y-6">
          {/* Prompt Controls Card */}
          <div className="bg-zinc-950 border border-zinc-800 rounded-2xl p-5 shadow-sm space-y-4">
            <div>
              <label className="text-xs font-semibold text-zinc-300 block mb-1.5 flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5 text-amber-400" />
                Story Concept / Narrative Prompt
              </label>
              <textarea
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                rows={3}
                placeholder="Describe your story idea or characters..."
                className="w-full bg-zinc-900 border border-zinc-800 rounded-xl p-3 text-sm text-zinc-100 placeholder-zinc-500 focus:outline-none focus:border-indigo-500 transition resize-none"
              />
            </div>

            {/* Controls Bar */}
            <div className="grid grid-cols-3 gap-3">
              <div>
                <label className="text-[11px] font-medium text-zinc-400 block mb-1">Visual Style</label>
                <select
                  value={visualStyle}
                  onChange={(e) => setVisualStyle(e.target.value)}
                  className="w-full bg-zinc-900 border border-zinc-800 rounded-xl px-2.5 py-1.5 text-xs text-zinc-200 focus:outline-none focus:border-indigo-500"
                >
                  <option value="3d_pixar">3D Pixar Animation</option>
                  <option value="cinematic">Cinematic Realism</option>
                  <option value="cyberpunk">Cyberpunk Neon</option>
                  <option value="dark_fantasy">Dark Fantasy</option>
                  <option value="anime">Anime Makoto Shinkai</option>
                </select>
              </div>

              <div>
                <label className="text-[11px] font-medium text-zinc-400 block mb-1">Duration</label>
                <select
                  value={duration}
                  onChange={(e) => setDuration(Number(e.target.value))}
                  className="w-full bg-zinc-900 border border-zinc-800 rounded-xl px-2.5 py-1.5 text-xs text-zinc-200 focus:outline-none focus:border-indigo-500"
                >
                  <option value={15}>15s (Quick Hook)</option>
                  <option value={30}>30s (Standard Short)</option>
                  <option value={45}>45s (Extended Arc)</option>
                </select>
              </div>

              <div>
                <label className="text-[11px] font-medium text-zinc-400 block mb-1">Motion Mode</label>
                <select
                  value={mode}
                  onChange={(e) => setMode(e.target.value)}
                  className="w-full bg-zinc-900 border border-zinc-800 rounded-xl px-2.5 py-1.5 text-xs text-zinc-200 focus:outline-none focus:border-indigo-500"
                >
                  <option value="cinematic_stills">Cinematic Stills (Ken Burns)</option>
                  <option value="generated_motion">Generated Motion (I2V)</option>
                </select>
              </div>
            </div>

            {/* Action Buttons */}
            <div className="flex items-center gap-3 pt-1">
              <button
                disabled={planning || !prompt}
                onClick={handlePlanBible}
                className="flex-1 py-2.5 bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold rounded-xl flex items-center justify-center gap-2 transition disabled:opacity-50 shadow-md shadow-indigo-600/20"
              >
                <Sparkles className="w-3.5 h-3.5" />
                {planning ? "Deconstructing Story..." : "1. Develop Production Bible"}
              </button>

              {bible && (
                <button
                  disabled={generating}
                  onClick={handleGenerate}
                  className="flex-1 py-2.5 bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold rounded-xl flex items-center justify-center gap-2 transition disabled:opacity-50 shadow-md shadow-emerald-600/20"
                >
                  <Play className="w-3.5 h-3.5" />
                  {generating ? "Rendering Pipeline..." : "2. Render Short Video"}
                </button>
              )}
            </div>
          </div>

          {/* Live Progress Bar if Generating */}
          {generating && (
            <div className="bg-zinc-900 border border-indigo-900/60 rounded-2xl p-4 shadow-lg space-y-2.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-indigo-300 flex items-center gap-2">
                  <div className="w-2 h-2 rounded-full bg-indigo-400 animate-ping" />
                  {progressStage}
                </span>
                <span className="font-mono text-zinc-400">{Math.round(progressValue * 100)}%</span>
              </div>
              <div className="w-full bg-zinc-950 rounded-full h-2 overflow-hidden">
                <div
                  className="bg-indigo-500 h-2 rounded-full transition-all duration-300"
                  style={{ width: `${progressValue * 100}%` }}
                />
              </div>
              <div className="flex justify-end">
                <button
                  onClick={handleCancel}
                  className="text-[11px] text-rose-400 hover:text-rose-300 font-medium"
                >
                  Cancel Generation
                </button>
              </div>
            </div>
          )}

          {/* Character Identity Sheet Viewer */}
          {bible && bible.characters && (
            <CharacterReferenceViewer characters={bible.characters} />
          )}

          {/* Storyboard View */}
          {bible && (
            <BibleStoryboard
              bible={bible}
              projectId={activeProjectId || selectedProject?.id}
              onSceneUpdated={(sc) => {
                const updated = { ...bible };
                const idx = updated.scenes.findIndex((s) => s.scene_id === sc.scene_id);
                if (idx !== -1) updated.scenes[idx] = sc;
                setBible(updated);
              }}
            />
          )}
        </div>

        {/* Right Column: 9:16 Video Player & Export Hub (5 cols) */}
        <div className="lg:col-span-5 space-y-6">
          {/* 9:16 Vertical Player */}
          <div className="bg-zinc-950 border border-zinc-800 rounded-2xl p-5 shadow-sm space-y-4">
            <h3 className="text-sm font-semibold text-zinc-200 flex items-center gap-2">
              <Play className="w-4 h-4 text-emerald-400" />
              9:16 Portrait Preview & Export Hub
            </h3>

            <div className="relative mx-auto aspect-[9/16] max-w-[280px] w-full bg-zinc-900 rounded-2xl overflow-hidden border border-zinc-800 shadow-2xl flex items-center justify-center">
              {selectedProject?.output_video_url ? (
                <video
                  src={selectedProject.output_video_url}
                  controls
                  className="w-full h-full object-cover"
                />
              ) : (
                <div className="text-center p-6 text-zinc-500 flex flex-col items-center gap-2">
                  <Film className="w-8 h-8 stroke-1 text-zinc-600" />
                  <span className="text-xs">Rendered vertical short will appear here</span>
                </div>
              )}

              {/* YouTube Shorts Safe-Zone Visual Guide Overlay */}
              <div className="absolute inset-0 pointer-events-none border border-dashed border-white/10 flex flex-col justify-between p-3 text-[9px] text-zinc-500 font-mono">
                <span>Safe Zone Top</span>
                <span className="text-center pb-8 opacity-60">Mobile Bottom Controls Safe Zone (260px)</span>
              </div>
            </div>

            {/* Video Metadata & QA Scorecard Button */}
            {selectedProject && (
              <div className="space-y-3 pt-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-zinc-400">Duration: {selectedProject.duration.toFixed(1)}s</span>
                  <span className="text-zinc-400 capitalize">Status: {selectedProject.status}</span>
                </div>

                <div className="flex items-center gap-2">
                  {selectedProject.output_video_url && (
                    <a
                      href={selectedProject.output_video_url}
                      download
                      className="flex-1 py-2 bg-zinc-800 hover:bg-zinc-700 text-white text-xs font-semibold rounded-xl flex items-center justify-center gap-2 transition"
                    >
                      <Download className="w-3.5 h-3.5" />
                      Download 1080p MP4
                    </a>
                  )}

                  {selectedProject.qa_report && (
                    <button
                      onClick={() => setShowQAReport(true)}
                      className="px-3 py-2 bg-indigo-950/80 border border-indigo-800 text-indigo-300 text-xs font-semibold rounded-xl flex items-center gap-1.5 hover:bg-indigo-900 transition"
                    >
                      <ShieldCheck className="w-4 h-4 text-emerald-400" />
                      QA Scorecard
                    </button>
                  )}
                </div>
              </div>
            )}
          </div>

          {/* Generation History List */}
          <div className="bg-zinc-950 border border-zinc-800 rounded-2xl p-5 shadow-sm space-y-3">
            <h3 className="text-xs font-semibold text-zinc-300 flex items-center gap-2">
              <History className="w-3.5 h-3.5 text-zinc-400" />
              Generation History ({projects.length})
            </h3>

            <div className="space-y-2 max-h-52 overflow-y-auto pr-1">
              {projects.map((p) => (
                <div
                  key={p.id}
                  onClick={() => {
                    setSelectedProject(p);
                    if (p.production_bible) setBible(p.production_bible);
                  }}
                  className={`p-2.5 rounded-xl border text-xs cursor-pointer transition flex items-center justify-between ${
                    selectedProject?.id === p.id
                      ? "bg-zinc-800/90 border-indigo-500 text-white"
                      : "bg-zinc-900/60 border-zinc-800/80 text-zinc-300 hover:border-zinc-700"
                  }`}
                >
                  <div className="truncate pr-2">
                    <p className="font-medium truncate">{p.title}</p>
                    <span className="text-[10px] text-zinc-400 capitalize">{p.mode}</span>
                  </div>
                  <span
                    className={`text-[10px] font-semibold px-2 py-0.5 rounded-full ${
                      p.status === "completed"
                        ? "bg-emerald-950 text-emerald-400 border border-emerald-800"
                        : "bg-amber-950 text-amber-400 border border-amber-800"
                    }`}
                  >
                    {p.status}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </main>

      {/* QA Audit Report Modal */}
      {showQAReport && selectedProject?.qa_report && (
        <QAReportModal
          report={selectedProject.qa_report}
          onClose={() => setShowQAReport(false)}
        />
      )}
    </div>
  );
}
export default App;
