import type { Scene } from './types'

export async function loadScene(cameraId: string): Promise<Scene> {
  const res = await fetch(`${import.meta.env.BASE_URL}scenes/${cameraId}.json`)
  if (!res.ok) throw new Error(`no scene for camera ${cameraId}`)
  return res.json()
}

export interface Latest {
  camera_id: string
  frame_ts: string
  vehicles: number
  congestion: number
  lanes: { lane: string; destination: string; category: string; n: number }[]
  attribution: string
}

export async function loadLatest(cameraId: string): Promise<Latest | null> {
  const res = await fetch(`/api/cameras/${cameraId}/latest`)
  return res.ok ? res.json() : null
}

/** Calls `onFrame` for each new frame the server stores; returns an unsubscribe. */
export function watchFrames(onFrame: (f: { camera_id: string }) => void): () => void {
  const es = new EventSource('/api/stream')
  es.addEventListener('frame', (e) => onFrame(JSON.parse((e as MessageEvent).data)))
  return () => es.close()
}

export interface CameraInfo {
  camera_id: string
  name: string
  expressway: string
  has_scene: boolean
  frame_ts: string
  vehicles: number
  congestion: number
}

export async function loadCameras(): Promise<CameraInfo[]> {
  const res = await fetch('/api/cameras')
  if (!res.ok) throw new Error(`cameras: ${res.status}`)
  return (await res.json()).cameras
}

export interface Flow {
  lanes: Record<string, string>
  points: { t: string; frames: number; lanes: Record<string, number> }[]
}

export interface Mix {
  points: { t: string; categories: Record<string, number> }[]
}

export async function loadFlow(cameraId: string): Promise<Flow | null> {
  const res = await fetch(`/api/cameras/${cameraId}/flow`)
  return res.ok ? res.json() : null
}

export async function loadMix(cameraId: string): Promise<Mix | null> {
  const res = await fetch(`/api/cameras/${cameraId}/history?bucket=hour`)
  return res.ok ? res.json() : null
}
