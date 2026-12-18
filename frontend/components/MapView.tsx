"use client";
import { useEffect, useRef } from "react";
import maplibregl from "maplibre-gl";
import { MapboxOverlay } from "@deck.gl/mapbox";
import { H3HexagonLayer } from "@deck.gl/geo-layers";
import { ScatterplotLayer, TextLayer } from "@deck.gl/layers";
import { latLngToCell } from "h3-js";

export type Hex = { h3: string; value: number };
export type BranchPt = { branch_id: number; cert: number; lat: number; lon: number; deposits_k: number; bank_name: string; branch_name?: string };
export type Marker = { lat: number; lon: number; kind: "open" | "close" | "relocate_from" | "relocate_to" | "retain" | "proposed" | "competitor" | "selected"; label?: string };

const STOPS: [number, number, number][] = [[14, 30, 62], [31, 78, 160], [36, 140, 200], [20, 184, 166], [132, 204, 22], [245, 158, 11]];
export function ramp(t: number): [number, number, number] {
  const x = Math.min(1, Math.max(0, t)) * (STOPS.length - 1); const i = Math.floor(x); const f = x - i;
  const a = STOPS[i], b = STOPS[Math.min(i + 1, STOPS.length - 1)];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}
const MK: Record<Marker["kind"], [number, number, number]> = {
  open: [16, 185, 129], relocate_to: [56, 189, 248], close: [224, 96, 107], relocate_from: [245, 158, 11], retain: [148, 163, 184],
  proposed: [16, 185, 129], competitor: [244, 114, 182], selected: [255, 255, 255],
};
const GLYPH: Record<Marker["kind"], string> = { open: "+", relocate_to: "R", close: "×", relocate_from: "r", retain: "", proposed: "+", competitor: "C", selected: "" };

export default function MapView(props: {
  hexes: Hex[]; domain: [number, number]; logScale?: boolean; branches: BranchPt[]; focalCert?: number | null; markers?: Marker[];
  onCellClick?: (h3: string) => void; onBranchClick?: (b: BranchPt) => void; onView?: (bbox: [number, number, number, number], zoom: number) => void;
  showBranches?: boolean; selectedCell?: string | null;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const ovRef = useRef<MapboxOverlay | null>(null);
  const cb = useRef(props); cb.current = props;

  useEffect(() => {
    if (!ref.current) return;
    const map = new maplibregl.Map({
      container: ref.current,
      style: "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
      center: [-87.85, 41.8], zoom: 8.6, attributionControl: { compact: true },
    });
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");
    const ov = new MapboxOverlay({ interleaved: false, layers: [] });
    map.addControl(ov as any);
    const emit = () => {
      const b = map.getBounds();
      cb.current.onView?.([b.getWest(), b.getSouth(), b.getEast(), b.getNorth()], map.getZoom());
    };
    map.on("moveend", emit); map.on("load", emit); setTimeout(emit, 50);
    map.on("click", (e) => {
      // branch clicks are handled by deck picking; this handles empty-map clicks -> res-9 cell
      const picked = (ov as any).pickObject?.({ x: e.point.x, y: e.point.y, radius: 4, layerIds: ["branches", "markers"] });
      if (picked) return;
      cb.current.onCellClick?.(latLngToCell(e.lngLat.lat, e.lngLat.lng, 9));
    });
    mapRef.current = map; ovRef.current = ov;
    return () => map.remove();
  }, []);

  useEffect(() => {
    const ov = ovRef.current; if (!ov) return;
    const [lo, hi] = props.domain;
    const norm = (v: number) => {
      if (props.logScale) { const a = Math.log1p(Math.max(lo, 0)), b = Math.log1p(Math.max(hi, 0)); return (Math.log1p(Math.max(v, 0)) - a) / (b - a || 1); }
      return (v - lo) / (hi - lo || 1);
    };
    const layers: any[] = [
      new H3HexagonLayer({
        id: "hex", data: props.hexes, getHexagon: (d: Hex) => d.h3, getFillColor: (d: Hex) => [...ramp(norm(d.value)), 170],
        extruded: false, stroked: false, pickable: false, updateTriggers: { getFillColor: [lo, hi, props.logScale] }, highPrecision: "auto",
      }),
    ];
    if (props.selectedCell) {
      layers.push(new H3HexagonLayer({ id: "sel", data: [{ h3: props.selectedCell }], getHexagon: (d: any) => d.h3, filled: false, stroked: true, getLineColor: [255, 255, 255], lineWidthMinPixels: 2 }));
    }
    if (props.showBranches !== false) {
      layers.push(new ScatterplotLayer({
        id: "branches", data: props.branches, getPosition: (d: BranchPt) => [d.lon, d.lat], pickable: true, radiusUnits: "pixels",
        getRadius: (d: BranchPt) => (props.focalCert && d.cert === props.focalCert ? 4.5 : 2.6),
        getFillColor: (d: BranchPt) => (props.focalCert && d.cert === props.focalCert ? [79, 140, 255, 255] : [203, 213, 225, 150]),
        getLineColor: [6, 11, 22], lineWidthMinPixels: 0.5, stroked: true,
        onClick: (info: any) => info.object && cb.current.onBranchClick?.(info.object),
        updateTriggers: { getRadius: props.focalCert, getFillColor: props.focalCert },
      }));
    }
    if (props.markers?.length) {
      layers.push(new ScatterplotLayer({ id: "markers", data: props.markers, getPosition: (d: Marker) => [d.lon, d.lat], radiusUnits: "pixels", getRadius: 9,
        getFillColor: (d: Marker) => [...MK[d.kind], 230], stroked: true, getLineColor: [255, 255, 255], lineWidthMinPixels: 1.5, pickable: true }));
      layers.push(new TextLayer({ id: "marker-glyphs", data: props.markers, getPosition: (d: Marker) => [d.lon, d.lat], getText: (d: Marker) => GLYPH[d.kind],
        getSize: 13, getColor: [6, 11, 22], fontWeight: 700, getTextAnchor: "middle", getAlignmentBaseline: "center" }));
    }
    ov.setProps({ layers, getTooltip: ({ object }: any) => object?.bank_name ? `${object.bank_name}\n${object.branch_name || ""}\n$${(object.deposits_k / 1000).toFixed(1)}M (June 30 2026)` : object?.label || null });
  }, [props.hexes, props.domain, props.logScale, props.branches, props.focalCert, props.markers, props.showBranches, props.selectedCell]);

  return <div ref={ref} className="h-full w-full" role="application" aria-label="Interactive map of the Chicago study area" />;
}
