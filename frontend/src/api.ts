import type { DuplicateCandidate, Observation } from "./types";

export const API = `${window.location.protocol}//${window.location.hostname}:8000`;

export async function getObservations(): Promise<Observation[]> {
  const response = await fetch(`${API}/api/observations`);
  if (!response.ok) throw new Error("Could not load observations");
  return response.json();
}

export async function getObservation(id: string): Promise<Observation> {
  const response = await fetch(`${API}/api/observations/${id}`);
  if (!response.ok) throw new Error("Could not refresh observation status");
  return response.json();
}

export async function getStats() {
  const response = await fetch(`${API}/api/dashboard/stats`);
  if (!response.ok) throw new Error("Could not load dashboard statistics");
  return response.json();
}

export async function getMapObservations() {
  const response = await fetch(`${API}/api/map/observations`);
  if (!response.ok) throw new Error("Could not load map observations");
  return response.json();
}

export async function submitImage(form: FormData): Promise<Observation> {
  const response = await fetch(`${API}/api/observations/image`, { method: "POST", body: form });
  if (!response.ok) throw new Error(await response.text());
  return response.json();
}

export async function submitVideo(form: FormData): Promise<Observation> {
  const response = await fetch(`${API}/api/observations/video`, { method: "POST", body: form });
  if (!response.ok) throw new Error(await response.text());
  return response.json();
}

export async function getModelStatus() {
  const response = await fetch(`${API}/api/model/status`);
  if (!response.ok) throw new Error("Could not load model status");
  return response.json();
}

export async function getDetectionResults(id: string) {
  const response = await fetch(`${API}/api/observations/${id}/detections`);
  if (!response.ok) throw new Error("Could not load detection details");
  return response.json();
}

export async function reviewObservation(id: string, action: "verify" | "reject") {
  const response = await fetch(`${API}/api/observations/${id}/${action}`, { method: "POST" });
  if (!response.ok) throw new Error("Review action failed");
  return response.json();
}

export async function getDuplicateCandidates(): Promise<DuplicateCandidate[]> {
  const response = await fetch(`${API}/api/duplicates/candidates`);
  if (!response.ok) throw new Error("Could not load duplicate candidates");
  return response.json();
}

export async function reviewDuplicate(id: string, action: "confirm" | "reject") {
  const response = await fetch(`${API}/api/duplicates/${id}/${action}`, { method: "POST" });
  if (!response.ok) throw new Error("Could not review duplicate candidate");
  return response.json();
}
