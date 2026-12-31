/**
 * StoryForge Studio — API Client
 */

export interface HardwareInfo {
  hardware: {
    device_name: string;
    vram_gb: number;
    ram_gb: number;
    cpu_threads: number;
    tier: string;
    has_cuda: boolean;
  };
  active_motion_provider: string;
  active_motion_type: string;
  colab_bridge_configured: boolean;
  colab_bridge_url: string;
}

export interface CharacterItem {
  character_id: string;
  name: string;
  species_or_age: string;
  anatomy_identifiers: string;
  clothing: string;
  colors: string[];
  voice_traits: string;
  fixed_seed: number;
}

export interface DialogueLine {
  speaker_id: string;
  text: string;
  emotion_tag: string;
  emotion_intensity: number;
}

export interface SceneItem {
  scene_id: string;
  scene_title: string;
  character_ids: string[];
  env_id: string;
  lines: DialogueLine[];
  visual_description: string;
  visual_url?: string;
  visual_web_url?: string;
  video_url?: string;
  video_web_url?: string;
  motion_type?: string;
  camera_direction: string;
  motion_description: string;
  duration_seconds: number;
}

export interface ProductionBible {
  schema_version: string;
  title: string;
  premise: string;
  brief: {
    genre: string;
    tone: string;
    visual_style: string;
    duration_seconds: number;
    aspect_ratio: string;
    theme: string;
  };
  characters: CharacterItem[];
  scenes: SceneItem[];
}

export interface Project {
  id: string;
  title: string;
  premise: string;
  status: "draft" | "rendering" | "completed" | "failed";
  mode: string;
  duration: number;
  output_video_url?: string;
  thumbnail_url?: string;
  error_message?: string;
  production_bible?: ProductionBible;
  scenes?: SceneItem[];
  qa_report?: any;
  created_at: number;
}

export const API_BASE = typeof window !== "undefined" && window.location.origin.includes(":5173")
  ? "http://localhost:8000/api"
  : "/api";

export async function fetchHardware(): Promise<HardwareInfo> {
  const res = await fetch(`${API_BASE}/system/hardware`);
  return res.json();
}

export async function planStoryBible(prompt: string, visual_style = "3d_pixar", target_duration = 30): Promise<ProductionBible> {
  const res = await fetch(`${API_BASE}/story/plan`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt, visual_style, target_duration }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function startGeneration(bible: ProductionBible, mode: string): Promise<{ job_id: string; project_id: string }> {
  const res = await fetch(`${API_BASE}/story/generate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ production_bible: bible, mode }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function fetchProjects(): Promise<Project[]> {
  const res = await fetch(`${API_BASE}/projects`);
  return res.json();
}

export async function fetchProject(id: string): Promise<Project> {
  const res = await fetch(`${API_BASE}/projects/${id}`);
  return res.json();
}

export async function regenerateScene(projectId: string, sceneId: string, newPrompt?: string): Promise<any> {
  const res = await fetch(`${API_BASE}/scene/regenerate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ project_id: projectId, scene_id: sceneId, new_prompt: newPrompt }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function cancelJob(jobId: string): Promise<any> {
  const res = await fetch(`${API_BASE}/jobs/${jobId}/cancel`, { method: "POST" });
  return res.json();
}
