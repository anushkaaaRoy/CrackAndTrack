import { useEffect, useMemo, useState } from "react";
import { MapContainer, TileLayer, CircleMarker, Popup, useMap } from "react-leaflet";
import { Activity, BarChart3, MapPinned, Settings, Upload, CheckSquare, LayoutDashboard, Search, Download, ShieldCheck, Copy } from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { API, getDuplicateCandidates, getMapObservations, getObservation, getObservations, getStats, reviewDuplicate, reviewObservation, submitImage, submitVideo, getModelStatus } from "./api";
import type { DuplicateCandidate, Observation } from "./types";

const nav = [
  ["Dashboard", LayoutDashboard], ["Submit", Upload], ["Map", MapPinned],
  ["Records", CheckSquare], ["Duplicates", Copy], ["Analytics", BarChart3], ["Settings", Settings],
] as const;

type GeoPoint = { latitude: number; longitude: number; accuracy: number };

function getCurrentLocation(): Promise<GeoPoint> {
  if (!navigator.geolocation) {
    return Promise.reject(new Error("Location is not supported by this browser."));
  }
  return new Promise((resolve, reject) => {
    navigator.geolocation.getCurrentPosition(
      ({ coords }) => resolve({
        latitude: coords.latitude,
        longitude: coords.longitude,
        accuracy: coords.accuracy,
      }),
      (error) => {
        const message = error.code === error.PERMISSION_DENIED
          ? "Location permission was denied. Allow location access in your browser settings and try again."
          : error.code === error.POSITION_UNAVAILABLE
            ? "Your current location is unavailable. Check device location services."
            : "Location request timed out. Please try again.";
        reject(new Error(message));
      },
      { enableHighAccuracy: true, timeout: 15000, maximumAge: 0 },
    );
  });
}

function App() {
  const [page, setPage] = useState("Dashboard");
  const [observations, setObservations] = useState<Observation[]>([]);
  const [stats, setStats] = useState<Record<string, number>>({});
  const [mapItems, setMapItems] = useState<any[]>([]);
  const [error, setError] = useState("");

  const refresh = async () => {
    try {
      const [records, totals, locations] = await Promise.all([getObservations(), getStats(), getMapObservations()]);
      setObservations(records);
      setStats(totals);
      setMapItems(locations);
      setError("");
    } catch {
      setError("Backend unavailable. Start the FastAPI server on port 8000.");
    }
  };

  useEffect(() => { refresh(); }, []);

  const severityData = useMemo(() => {
    const counts: Record<string, number> = {};
    observations.forEach((item) => { counts[item.severity] = (counts[item.severity] || 0) + 1; });
    return Object.entries(counts).map(([name, value]) => ({ name, value }));
  }, [observations]);

  return (
    <div className="app-shell">
      <aside>
        <div className="brand"><div className="brand-mark"><Activity size={20} /></div><span>CrackAndTrack</span></div>
        <nav>{nav.map(([label, Icon]) => (
          <button className={page === label ? "active" : ""} onClick={() => setPage(label)} key={label}>
            <Icon size={18} /><span>{label}</span>
          </button>
        ))}</nav>
        <div className="system-status"><span className="status-dot" /> Backend connected</div>
      </aside>
      <main>
        <header><div><p className="eyebrow">Infrastructure intelligence</p><h1>{page}</h1></div>
          <button className="primary" onClick={() => setPage("Submit")}><Upload size={16} /> Submit observation</button>
        </header>
        {error && <div className="alert">{error}</div>}
        {page === "Dashboard" && <Dashboard stats={stats} observations={observations} severityData={severityData} mapItems={mapItems} />}
        {page === "Submit" && <Submit onComplete={refresh} />}
        {page === "Map" && <MapPage items={mapItems} />}
        {page === "Records" && <Records observations={observations} refresh={refresh} />}
        {page === "Duplicates" && <Duplicates />}
        {page === "Analytics" && <Analytics severityData={severityData} observations={observations} />}
        {page === "Settings" && <SettingsPage />}
      </main>
    </div>
  );
}

function Dashboard({ stats, observations, severityData, mapItems }: {
  stats: Record<string, number>;
  observations: Observation[];
  severityData: Array<{name:string; value:number}>;
  mapItems: any[];
}) {
  const cards = [
    ["Total observations", stats.total_observations ?? 0, "database"],
    ["Unique potholes", stats.total_unique_potholes ?? 0, "tracked"],
    ["High severity", stats.high_severity ?? 0, "requires attention"],
    ["Awaiting verification", stats.awaiting_verification ?? 0, "review queue"],
    ["Possible duplicates", stats.possible_duplicates ?? 0, "human review"],
  ];
  return <>
    <section className="stats-grid">{cards.map(([title, value, caption]) =>
      <article className="stat-card" key={title}><p>{title}</p><strong>{value}</strong><span>{caption}</span></article>)}</section>
    <section className="dashboard-grid">
      <article className="panel chart-panel"><div className="panel-head"><div><p className="eyebrow">Distribution</p><h2>Severity overview</h2></div></div>
        <div className="chart"><ResponsiveContainer width="100%" height="100%">
          <BarChart data={severityData.length ? severityData : [{name:"No data",value:0}]}>
            <CartesianGrid strokeDasharray="3 3" stroke="#26364c" /><XAxis dataKey="name" stroke="#8fa1b8" /><YAxis stroke="#8fa1b8" allowDecimals={false} /><Tooltip />
            <Bar dataKey="value" fill="#3b82f6" radius={[5,5,0,0]} />
          </BarChart>
        </ResponsiveContainer></div>
      </article>
      <article className="panel"><div className="panel-head"><div><p className="eyebrow">Latest</p><h2>Recent observations</h2></div></div>
        {observations.slice(0,5).map(item => <div className="observation-row" key={item.id}>
          <div className={`severity-icon ${item.severity.toLowerCase()}`}>{item.severity[0]}</div>
          <div><strong>{item.source_type} observation</strong><span>{new Date(item.created_at).toLocaleString()}</span></div>
          <b>{item.severity}</b>
        </div>)}
        {!observations.length && <div className="empty">No observations in the database yet.</div>}
      </article>
    </section>
    <MapPreview items={mapItems} />
  </>;
}

function MapViewport({ center, items }: { center?: [number, number]; items: any[] }) {
  const map = useMap();
  useEffect(() => {
    if (center) {
      map.setView(center, 14);
    } else if (items.length) {
      map.fitBounds(items.map(item => [item.latitude, item.longitude] as [number, number]), { padding: [24, 24], maxZoom: 15 });
    } else {
      map.setView([0, 0], 2);
    }
  }, [center?.[0], center?.[1], items, map]);
  return null;
}

function MapPreview({ items, center, currentLocation }: {
  items: any[];
  center?: [number, number];
  currentLocation?: GeoPoint | null;
}) {
  const defaultCenter: [number, number] = [0, 0];
  const mapCenter = center ?? defaultCenter;
  return <article className="panel map-panel"><div className="panel-head"><div><p className="eyebrow">Location</p><h2>Road-condition map</h2></div></div>
    <div className="map-box"><MapContainer center={mapCenter} zoom={center ? 14 : 5} style={{height:"100%",width:"100%"}}>
      <MapViewport center={center} items={items} />
      <TileLayer attribution='&copy; OpenStreetMap' url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" />
      {items.map(item => <CircleMarker key={item.id} center={[item.latitude,item.longitude]} radius={7} pathOptions={{color:item.severity==="High"?"#ef4444":item.severity==="Medium"?"#f59e0b":"#22c55e"}}>
        <Popup><strong>{item.severity} estimated severity</strong><br/>
          {item.track_id !== undefined ? `Video track ${item.track_id}` : "Observation"}<br/>
          Observed: {new Date(item.observed_at).toLocaleString()}<br/>
          Detections: {item.detection_count}<br/>
          Status: {item.verification_status}<br/>
          {item.gps_accuracy_m != null && <>GPS accuracy: about {Math.round(item.gps_accuracy_m)} m<br/></>}
          Model mode: {item.model_mode}</Popup></CircleMarker>)}
      {currentLocation && <CircleMarker center={[currentLocation.latitude,currentLocation.longitude]} radius={9} pathOptions={{color:"#60a5fa",fillColor:"#60a5fa",fillOpacity:0.9}}>
        <Popup>Your current location (accuracy about {Math.round(currentLocation.accuracy)} m)</Popup></CircleMarker>}
    </MapContainer></div>{!items.length && <p className="empty">No geolocated observations match these filters.</p>}
  </article>;
}

function localDateTimeNow() {
  const now = new Date();
  now.setMinutes(now.getMinutes() - now.getTimezoneOffset());
  return now.toISOString().slice(0, 16);
}

function Submit({ onComplete }: { onComplete: () => void }) {
  const [kind, setKind] = useState<"image"|"video">("image");
  const [file, setFile] = useState<File | null>(null);
  const [latitude, setLatitude] = useState("");
  const [longitude, setLongitude] = useState("");
  const [location, setLocation] = useState<GeoPoint | null>(null);
  const [locating, setLocating] = useState(false);
  const [locationMessage, setLocationMessage] = useState("");
  const [gpxFile, setGpxFile] = useState<File | null>(null);
  const [observedAt, setObservedAt] = useState(localDateTimeNow);
  const [submitting, setSubmitting] = useState(false);
  const [message, setMessage] = useState("");
  const [result, setResult] = useState<Observation | null>(null);
  const [modelStatus, setModelStatus] = useState<any>(null);

  useEffect(() => {
    getModelStatus().then(setModelStatus).catch(() => setModelStatus({status:"inference_failed",error:"Model status unavailable"}));
  }, []);

  useEffect(() => {
    if (!result || result.source_type !== "video" || !["queued", "processing"].includes(result.processing_status)) return;
    const timer = window.setInterval(async () => {
      try {
        const updated = await getObservation(result.id);
        setResult(updated);
        if (!["queued", "processing"].includes(updated.processing_status)) onComplete();
      } catch {
        setMessage("Could not refresh video processing status. Check the backend connection.");
      }
    }, 1500);
    return () => window.clearInterval(timer);
  }, [result?.id, result?.processing_status, onComplete]);

  const submit = async () => {
    if (!file) { setMessage("Select a file to continue."); return; }
    const form = new FormData();
    form.append("file", file);
    if (latitude) form.append("latitude", latitude);
    if (longitude) form.append("longitude", longitude);
    if (location) {
      form.append("gps_accuracy_m", String(location.accuracy));
      form.append("location_source", "browser");
    }
    if (observedAt) form.append("observed_at", new Date(observedAt).toISOString());
    if (kind === "video" && gpxFile) form.append("gps_track_file", gpxFile);
    setSubmitting(true);
    try {
      const result = kind === "image" ? await submitImage(form) : await submitVideo(form);
      setResult(result);
      setMessage(result.source_type === "video" && ["queued", "processing"].includes(result.processing_status)
        ? "Video accepted. Tracking and analysis are processing in the background."
        : result.model_mode === "trained"
        ? `AI processing complete: ${result.detection_count} unique pothole track(s) detected.`
        : result.model_mode === "failed"
          ? "Inference failed. The model error is shown below; no demo detections were substituted."
          : "Demo mode: this submission has no AI predictions.");
      onComplete();
    } catch (e: any) { setMessage(e.message || "Upload failed"); }
    finally { setSubmitting(false); }
  };

  const captureLocation = async () => {
    setLocating(true);
    setLocationMessage("Requesting your current location…");
    try {
      const point = await getCurrentLocation();
      setLocation(point);
      setLatitude(String(point.latitude));
      setLongitude(String(point.longitude));
      setLocationMessage(`Location captured (accuracy about ${Math.round(point.accuracy)} m).`);
    } catch (error) {
      setLocationMessage(error instanceof Error ? error.message : "Could not determine your location.");
    } finally {
      setLocating(false);
    }
  };

  const clearLocation = () => {
    setLocation(null);
    setLatitude("");
    setLongitude("");
    setLocationMessage("No location will be attached to this observation.");
  };

  return <section className="submit-layout"><article className="panel">
    <div className="panel-head"><div><p className="eyebrow">Evidence</p><h2>Add road observation</h2></div></div>
    <div className="segmented"><button className={kind==="image"? "active":""} onClick={()=>setKind("image")}>Image</button><button className={kind==="video"? "active":""} onClick={()=>setKind("video")}>Video</button></div>
    <label className="upload-zone"><Upload size={28}/><strong>Choose {kind}</strong><span>{kind==="image"?"JPG, JPEG or PNG up to 50 MB":"MP4, MPEG, AVI or MOV up to 500 MB"}</span><input type="file" accept={kind==="image"?"image/jpeg,image/png":"video/mp4,video/mpeg,video/x-msvideo,video/quicktime"} onChange={e=>setFile(e.target.files?.[0]||null)} /></label>
    {file && <p className="file-name">{file.name}</p>}
    {kind === "video" && <label className="field-label">Optional timestamped GPS track (.gpx)
      <input type="file" accept=".gpx,application/gpx+xml" onChange={e=>setGpxFile(e.target.files?.[0]||null)} />
    </label>}
    {gpxFile && kind === "video" && <p className="file-name">GPS track: {gpxFile.name}</p>}
    <label className="field-label">Observation time
      <input type="datetime-local" value={observedAt} onChange={e=>setObservedAt(e.target.value)} />
    </label>
    <p className="location-note">Use the time the photo/video was captured (not upload time) to align a GPX track. A timezone-aware image EXIF capture time takes precedence when present.</p>
    <div className="location-control">
      <div><strong>Observation location</strong><span>Use your device location or leave it unavailable.</span></div>
      <div className="location-actions">
        <button type="button" className="secondary" onClick={captureLocation} disabled={locating}>{locating ? "Locating…" : "Use my current location"}</button>
        {(location || latitude || longitude) && <button type="button" className="text-button" onClick={clearLocation}>Clear</button>}
      </div>
      {locationMessage && <p className="location-message">{locationMessage}</p>}
      <p className="location-note">Your browser will ask permission. This captures one location for this report when submitted; it does not track you continuously. For older photos, device location may differ from the place the photo was taken.</p>
    </div>
    <button className="primary full" onClick={submit} disabled={submitting}>{submitting ? "Submitting…" : "Submit and analyse"}</button>
    {message && <div className="message">{message}</div>}
    {modelStatus && <div className="model-status"><b>Model status:</b> {modelStatus.status === "model_ready" ? "Ready" : modelStatus.status === "model_not_configured" ? "Model not configured" : "Inference failed"}{modelStatus.error ? <span>{modelStatus.error}</span> : null}</div>}
    {result && kind === "image" && <div className="result-summary">
      <div className="evidence-grid">
        <figure><figcaption>Original evidence</figcaption><img src={`${API}/${result.evidence_path}`} alt="Original uploaded road evidence" /></figure>
        {result.annotated_path && <figure><figcaption>AI-annotated evidence</figcaption><img src={`${API}/${result.annotated_path}`} alt="YOLO annotated pothole detections" /></figure>}
      </div>
      {result.model_mode === "trained" && result.detection_count === 0 && <p>No potholes detected in this image.</p>}
      <div className="detection-summary">
        <span><b>{result.detection_count}</b> detections</span>
        <span><b>{result.confidence ? result.confidence.toFixed(3) : "—"}</b> confidence</span>
        <span><b>{result.severity}</b> estimated severity</span>
        <span><b>{result.inference_time_ms.toFixed(1)} ms</b> inference time</span>
      </div>
      {result.priority_reasons && <p className="muted">{result.priority_reasons}</p>}
    </div>}
    {result?.source_type === "video" && <div className="result-summary">
      <p>Processing status: <b>{result.processing_status}</b> {["queued", "processing"].includes(result.processing_status) && `(${result.processing_progress}%)`}</p>
      {result.processing_error && <p className="alert">{result.processing_error}</p>}
      {result.processing_status === "completed" && <p>{result.track_count} unique ByteTrack track(s); {result.detection_count} reported pothole(s).</p>}
      {result.annotated_path && <a href={`${API}/${result.annotated_path}`} target="_blank" rel="noreferrer">Open annotated video</a>}
      {result.priority_reasons && <p className="muted">{result.priority_reasons}</p>}
    </div>}
  </article><article className="panel safety"><ShieldCheck/><h2>Safety and privacy</h2><p>Upload only after a journey or when safely stationary. Raw contributor media is not made public. Location fields are optional.</p></article></section>;
}

function MapPage({ items }: { items: any[] }) {
  const [location, setLocation] = useState<GeoPoint | null>(null);
  const [locationMessage, setLocationMessage] = useState("");
  const [locating, setLocating] = useState(false);
  const [severity, setSeverity] = useState("all");
  const [verification, setVerification] = useState("all");
  const filtered = items.filter(item =>
    (severity === "all" || item.severity.toLowerCase() === severity) &&
    (verification === "all" || item.verification_status === verification),
  );
  const locate = async () => {
    setLocating(true);
    setLocationMessage("");
    try {
      setLocation(await getCurrentLocation());
    } catch (error) {
      setLocationMessage(error instanceof Error ? error.message : "Could not determine your location.");
    } finally {
      setLocating(false);
    }
  };
  const center: [number, number] | undefined = location ? [location.latitude, location.longitude] : undefined;
  return <section className="panel full-map">
    <div className="map-toolbar">
      <p className="location-note">Markers show saved observation coordinates, not live device tracking. Use “Locate me” to center the map on your current position.</p>
      <label>Severity <select value={severity} onChange={e=>setSeverity(e.target.value)}><option value="all">All</option><option value="high">High</option><option value="medium">Medium</option><option value="low">Low</option><option value="unknown">Unknown</option></select></label>
      <label>Review <select value={verification} onChange={e=>setVerification(e.target.value)}><option value="all">All</option><option value="pending">Pending</option><option value="verified">Verified</option><option value="rejected">Rejected</option></select></label>
      <button type="button" className="secondary" onClick={locate} disabled={locating}>{locating ? "Locating…" : "Locate me"}</button>
    </div>
    {locationMessage && <p className="location-message">{locationMessage}</p>}
    <MapPreview items={filtered} center={center} currentLocation={location}/>
  </section>;
}

function Records({ observations, refresh }: { observations: Observation[]; refresh:()=>void }) {
  const [query,setQuery] = useState("");
  const filtered = observations.filter(item => `${item.id} ${item.severity} ${item.verification_status}`.toLowerCase().includes(query.toLowerCase()));
  const act = async(id:string,action:"verify"|"reject") => { await reviewObservation(id,action); refresh(); };
  return <section className="panel"><div className="toolbar"><div className="search"><Search size={16}/><input value={query} onChange={e=>setQuery(e.target.value)} placeholder="Search observations"/></div><a className="secondary" href={`${API}/api/reports/export`}><Download size={16}/> Export CSV</a></div>
    <div className="table-wrap"><table><thead><tr><th>ID</th><th>Date</th><th>Source</th><th>Severity</th><th>Confidence</th><th>Status</th><th>Actions</th></tr></thead><tbody>
      {filtered.map(item=><tr key={item.id}><td>{item.id.slice(0,8)}</td><td>{new Date(item.created_at).toLocaleString()}</td><td>{item.source_type}</td><td><span className={`badge ${item.severity.toLowerCase()}`}>{item.severity}</span></td><td>{item.confidence ? item.confidence.toFixed(2) : "—"}</td><td>{item.verification_status}</td><td><button onClick={()=>act(item.id,"verify")} className="text-button">Verify</button><button onClick={()=>act(item.id,"reject")} className="text-button danger">Reject</button></td></tr>)}
    </tbody></table></div>{!filtered.length && <div className="empty">No matching records.</div>}
  </section>;
}

function Duplicates() {
  const [candidates, setCandidates] = useState<DuplicateCandidate[]>([]);
  const [error, setError] = useState("");
  const refresh = async () => {
    try { setCandidates(await getDuplicateCandidates()); setError(""); }
    catch (e) { setError(e instanceof Error ? e.message : "Could not load candidates."); }
  };
  useEffect(() => { refresh(); }, []);
  const review = async (id: string, action: "confirm" | "reject") => {
    try { await reviewDuplicate(id, action); await refresh(); }
    catch (e) { setError(e instanceof Error ? e.message : "Could not review candidate."); }
  };
  return <section className="panel">
    <div className="panel-head"><div><p className="eyebrow">Human review required</p><h2>Possible duplicate reports</h2></div></div>
    {error && <div className="alert">{error}</div>}
    {candidates.map(candidate => <article className="duplicate-card" key={candidate.id}>
      <div><strong>{candidate.first.severity} report</strong><span>{candidate.first.source_type} · {new Date(candidate.first.observed_at).toLocaleString()} · {candidate.first.id.slice(0,8)}</span></div>
      <div><strong>{candidate.second.severity} report</strong><span>{candidate.second.source_type} · {new Date(candidate.second.observed_at).toLocaleString()} · {candidate.second.id.slice(0,8)}</span></div>
      <p>{Math.round(candidate.distance_m)} m apart · {candidate.time_delta_hours.toFixed(1)} hours apart; GPS accuracy was included in the matching radius when available.</p>
      <div><button className="primary" onClick={()=>review(candidate.id,"confirm")}>Same pothole</button><button className="secondary" onClick={()=>review(candidate.id,"reject")}>Different potholes</button></div>
    </article>)}
    {!candidates.length && !error && <div className="empty">No duplicate candidates need review.</div>}
  </section>;
}

function Analytics({ severityData, observations }: {severityData:any[]; observations:Observation[]}) {
  return <section className="analytics-grid"><article className="panel"><div className="panel-head"><h2>Potholes by severity</h2></div><div className="chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={severityData}><XAxis dataKey="name" stroke="#8fa1b8"/><YAxis stroke="#8fa1b8"/><Tooltip/><Bar dataKey="value" fill="#3b82f6"/></BarChart></ResponsiveContainer></div></article>
  <article className="panel"><div className="panel-head"><h2>Model status</h2></div><div className="metric"><span>Trained-model records</span><strong>{observations.filter(o=>o.model_mode==="trained").length}</strong></div><div className="metric"><span>Demo-state records</span><strong>{observations.filter(o=>o.model_mode==="demo").length}</strong></div><p className="muted">Validation and held-out test metrics are saved as evaluation JSON outside the application database; this dashboard does not present unverified benchmark claims.</p></article></section>;
}

function SettingsPage() {
  return <section className="panel settings"><h2>Model and processing configuration</h2><p className="muted">Configuration is controlled by environment variables and applied at backend startup.</p><div className="settings-row"><div><strong>Primary model</strong><span>Set MODEL_PATH to a trained YOLO26s D40-only checkpoint; YOLOv8n remains available as a baseline.</span></div><b className="badge medium">Model must be configured</b></div><div className="settings-row"><div><strong>Confidence threshold</strong><span>Default detection threshold</span></div><b>0.25</b></div><div className="settings-row"><div><strong>Duplicate search radius and time window</strong><span>Candidate matching; uncertain candidates always require human review.</span></div><b>75 m · 168 h</b></div><p className="muted">Severity is estimated from image bounding-box area and is not a measured pothole depth or road-safety determination.</p></section>;
}

export default App;
