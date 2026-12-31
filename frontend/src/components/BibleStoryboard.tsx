import React, { useState } from "react";
import { ProductionBible, SceneItem, regenerateScene } from "../api";
import { RefreshCw, Play, Volume2, Sparkles, Film } from "lucide-react";

interface Props {
  bible: ProductionBible;
  projectId?: string;
  onSceneUpdated?: (updatedScene: SceneItem) => void;
}

export const BibleStoryboard: React.FC<Props> = ({ bible, projectId, onSceneUpdated }) => {
  const [regeneratingSceneId, setRegeneratingSceneId] = useState<string | null>(null);

  const handleRegenerate = async (sceneId: string) => {
    if (!projectId) return;
    setRegeneratingSceneId(sceneId);
    try {
      const res = await regenerateScene(projectId, sceneId);
      if (res.scene && onSceneUpdated) {
        onSceneUpdated(res.scene);
      }
    } catch (e) {
      alert(`Scene regeneration failed: ${e}`);
    } finally {
      setRegeneratingSceneId(null);
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-semibold text-zinc-200 flex items-center gap-2">
          <Film className="w-4 h-4 text-indigo-400" />
          Production Storyboard ({bible.scenes.length} Scenes)
        </h3>
        <span className="text-xs text-zinc-400">
          Aspect: {bible.brief.aspect_ratio} • Style: {bible.brief.visual_style}
        </span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        {bible.scenes.map((scene, idx) => {
          const firstLine = scene.lines?.[0];
          const hasImage = !!scene.visual_web_url;
          const hasVideo = !!scene.video_web_url;
          const isRegen = regeneratingSceneId === scene.scene_id;

          return (
            <div
              key={scene.scene_id}
              className="bg-zinc-900 border border-zinc-800 rounded-2xl p-4 flex flex-col justify-between shadow-sm hover:border-zinc-700 transition"
            >
              <div>
                {/* Header */}
                <div className="flex items-center justify-between mb-2">
                  <span className="text-xs font-bold text-zinc-400">Shot {idx + 1}</span>
                  <span className="text-[11px] bg-zinc-800 text-zinc-300 px-2 py-0.5 rounded-full font-mono">
                    {scene.duration_seconds}s
                  </span>
                </div>

                {/* Visual Preview */}
                <div className="relative aspect-[9/16] max-h-56 w-full bg-zinc-950 rounded-xl overflow-hidden mb-3 border border-zinc-800 flex items-center justify-center">
                  {hasVideo ? (
                    <video
                      src={scene.video_web_url}
                      className="w-full h-full object-cover"
                      controls
                    />
                  ) : hasImage ? (
                    <img
                      src={scene.visual_web_url}
                      alt={scene.scene_title}
                      className="w-full h-full object-cover"
                    />
                  ) : (
                    <div className="text-zinc-600 flex flex-col items-center gap-1.5 p-4 text-center">
                      <Sparkles className="w-6 h-6 stroke-1" />
                      <span className="text-[11px]">Diffusion ready</span>
                    </div>
                  )}

                  {scene.motion_type && (
                    <span className="absolute bottom-2 left-2 text-[10px] bg-black/70 backdrop-blur-md text-zinc-300 px-2 py-0.5 rounded-full border border-white/10">
                      {scene.motion_type === "generated_motion" ? "AI Motion" : "Ken Burns 4K"}
                    </span>
                  )}
                </div>

                {/* Dialogue Line & Emotion Tag */}
                {firstLine && (
                  <div className="mb-2 bg-zinc-950/60 p-2.5 rounded-xl border border-zinc-800/60">
                    <div className="flex items-center gap-1.5 mb-1">
                      <Volume2 className="w-3 h-3 text-indigo-400" />
                      <span className="text-[11px] font-semibold text-zinc-300 capitalize">{firstLine.speaker_id}</span>
                      <span className="text-[10px] bg-indigo-950/80 text-indigo-300 border border-indigo-800/50 px-1.5 py-0.2 rounded-full ml-auto">
                        {firstLine.emotion_tag} ({Math.round(firstLine.emotion_intensity * 100)}%)
                      </span>
                    </div>
                    <p className="text-xs text-zinc-300 italic line-clamp-2">"{firstLine.text}"</p>
                  </div>
                )}

                {/* Motion Prompt */}
                <p className="text-[11px] text-zinc-400 line-clamp-2 mb-3">
                  <span className="font-semibold text-zinc-300">Camera: </span>
                  {scene.motion_description}
                </p>
              </div>

              {/* Action */}
              {projectId && (
                <button
                  disabled={isRegen}
                  onClick={() => handleRegenerate(scene.scene_id)}
                  className="w-full mt-2 py-1.5 bg-zinc-800 hover:bg-zinc-700 text-zinc-200 text-xs font-medium rounded-xl flex items-center justify-center gap-1.5 transition disabled:opacity-50"
                >
                  <RefreshCw className={`w-3 h-3 ${isRegen ? "animate-spin" : ""}`} />
                  {isRegen ? "Diffusing..." : "Regenerate Shot"}
                </button>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};
