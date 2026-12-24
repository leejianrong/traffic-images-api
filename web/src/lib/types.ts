
export interface Lane {
  name: string
  destination: string
  toward_camera: boolean
  points: [number, number, number][]
}

export interface Scene {
  camera_id: string
  title: string
  width: number
  height: number
  palette: Record<string, string>
  rows: string[]
  lanes: Lane[]
  attribution: string
}

export interface LaneCount {
  lane: string
  destination: string
  category: string
  n: number
}
