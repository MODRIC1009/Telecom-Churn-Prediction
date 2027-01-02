import { useEffect, useMemo, useRef, useState } from "react";
import { Code } from "../lib/catalog";
import { Country, useT, num, compact, pct, download } from "./common";
import { Stats, Slider } from "./five";
import { spatial } from "../lib/research6";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

const cities = {
  ARE: "Dubai",
  SAU: "Riyadh",
  BHR: "Manama",
  KWT: "Kuwait City",
  OMN: "Muscat",
  QAT: "Doha",
};
type City = ReturnType<typeof spatial>;
function color(p: City["points"][number], layer: number) {
  const ratio =
    layer === 0
      ? Math.log1p(p.people) / 12
      : layer === 1
        ? p.light / 255
        : layer === 2
          ? Math.min(1, p.height / 850)
          : layer === 3
            ? p.load
              ? (p.load - p.served) / p.load
              : 0
            : Math.min(1, Math.max(0, (p.pop - p.old) / 4000));
  return new THREE.Color(p.height <= 0 && !p.people ? 0x082141 : 0x173c56).lerp(
    new THREE.Color(layer === 1 ? 0xffca70 : layer === 3 ? 0xfa5364 : 0x16cbbb),
    ratio,
  );
}
function World({
  city,
  layer,
  flat,
  animate,
}: {
  city: City;
  layer: number;
  flat: boolean;
  animate: boolean;
}) {
  const host = useRef<HTMLDivElement>(null),
    [failed, fail] = useState(false);
  const view = useRef(new THREE.Vector3(21, 24, 27));
  useEffect(() => {
    const root = host.current;
    if (!root || flat || failed) return;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch {
      fail(true);
      return;
    }
    renderer.setPixelRatio(Math.min(1.65, devicePixelRatio));
    root.appendChild(renderer.domElement);
    const scene = new THREE.Scene(),
      camera = new THREE.PerspectiveCamera(38, 1, 0.1, 160);
    camera.position.copy(view.current);
    const orbit = new OrbitControls(camera, renderer.domElement);
    orbit.maxPolarAngle = 1.42;
    orbit.minDistance = 9;
    orbit.maxDistance = 65;
    orbit.enableDamping = animate;
    orbit.target.set(0, 0, 0);
    const sun = new THREE.DirectionalLight(0xfff3cd, 2.25);
    sun.position.set(8, 25, 15);
    scene.add(sun, new THREE.HemisphereLight(0xa5e9ff, 0x305888, 1.9));
    const hex = new THREE.InstancedMesh(
      new THREE.CylinderGeometry(0.56, 0.56, 1, 6),
      new THREE.MeshStandardMaterial({ roughness: 0.72 }),
      576,
    );
    const tower = new THREE.InstancedMesh(
      new THREE.BoxGeometry(),
      new THREE.MeshStandardMaterial({ metalness: 0.2 }),
      1728,
    );
    const tmp = new THREE.Object3D();
    const coords = city.points.map(
      (p) =>
        new THREE.Vector3(
          (p.x - 11.5 + (p.z % 2) * 0.5) * 0.98,
          0.2 + Math.max(0, p.height) / 390,
          (p.z - 11.5) * 0.86,
        ),
    );
    let count = 0;
    for (const p of city.points) {
      const v = coords[p.i];
      tmp.position.set(v.x, v.y / 2, v.z);
      tmp.scale.set(1, v.y, 1);
      tmp.updateMatrix();
      hex.setMatrixAt(p.i, tmp.matrix);
      hex.setColorAt(p.i, color(p, layer));
      if (p.people > 400 && layer !== 2)
        for (let k = 0; k < 3; k++) {
          const scale =
            Math.min(3, Math.sqrt(p.people) / 68) *
            (0.35 + 0.65 * Math.abs(Math.sin(73 * p.i + k)));
          tmp.position.set(
            v.x + 0.22 * Math.cos(k * 2.1),
            v.y + scale / 2,
            v.z + 0.22 * Math.sin(k * 2.1),
          );
          tmp.scale.set(0.155, scale + 0.01, 0.16);
          tmp.updateMatrix();
          tower.setMatrixAt(count, tmp.matrix);
          tower.setColorAt(
            count++,
            new THREE.Color(k === 0 ? 0xc4f7ff : 0x539ed0),
          );
        }
    }
    tower.count = count;
    scene.add(hex, tower);
    const dots: THREE.Mesh[] = [],
      curves: THREE.QuadraticBezierCurve3[] = [];
    const live = city.nodes.filter((i) => !city.points[i].failed);
    for (const i of city.nodes) {
      const dead = city.points[i].failed,
        v = coords[i].clone();
      v.y += 2.6;
      const mast = new THREE.Mesh(
        new THREE.CylinderGeometry(0.045, 0.09, 2.6),
        new THREE.MeshBasicMaterial({ color: dead ? 0xff4059 : 0xffc268 }),
      );
      mast.position.copy(v);
      mast.position.y -= 1.3;
      scene.add(mast);
      const bead = new THREE.Mesh(
        new THREE.SphereGeometry(0.17, 10, 8),
        mast.material,
      );
      bead.position.copy(v);
      scene.add(bead);
      if (dead || i === live[0]) continue;
      const j = live
        .slice(0, live.indexOf(i))
        .sort((a, b) => coords[a].distanceTo(v) - coords[b].distanceTo(v))[0];
      const w = coords[j].clone();
      w.y += 2.6;
      const mid = v.clone().lerp(w, 0.5);
      mid.y += 1.8;
      const path = new THREE.QuadraticBezierCurve3(v, mid, w);
      const line = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(path.getPoints(28)),
        new THREE.LineBasicMaterial({
          color: 0x75f6ff,
          transparent: true,
          opacity: 0.75,
        }),
      );
      const dot = new THREE.Mesh(
        new THREE.SphereGeometry(0.095, 8, 6),
        new THREE.MeshBasicMaterial({ color: 0xffffff }),
      );
      scene.add(line, dot);
      curves.push(path);
      dots.push(dot);
    }
    let frame = 0;
    function render(time: number) {
      orbit.update();
      dots.forEach((d, i) =>
        d.position.copy(curves[i].getPoint((time * 0.0004 + i * 0.23) % 1)),
      );
      renderer.render(scene, camera);
      if (animate) frame = requestAnimationFrame(render);
    }
    const paint = () => {
      if (!animate) renderer.render(scene, camera);
    };
    orbit.addEventListener("change", paint);
    const resize = new ResizeObserver(() => {
      camera.aspect = root.clientWidth / root.clientHeight;
      camera.fov = THREE.MathUtils.radToDeg(
        2 * Math.atan(Math.max(0.325, 0.42 / camera.aspect)),
      );
      camera.updateProjectionMatrix();
      renderer.setSize(root.clientWidth, root.clientHeight);
      paint();
    });
    resize.observe(root);
    render(1);
    return () => {
      view.current.copy(camera.position);
      cancelAnimationFrame(frame);
      resize.disconnect();
      orbit.dispose();
      scene.traverse((o) => {
        if (o instanceof THREE.Mesh || o instanceof THREE.Line) {
          o.geometry.dispose();
          o.material.dispose();
          if (o instanceof THREE.InstancedMesh) o.dispose();
        }
      });
      renderer.dispose();
      renderer.forceContextLoss();
      renderer.domElement.remove();
    };
  }, [city, layer, flat, failed, animate]);
  return (
    <div ref={host} className="world6">
      {(flat || failed) && (
        <svg viewBox="0 0 240 240" aria-label="City grid">
          {city.points.map((p) => (
            <g key={p.i}>
              <rect
                x={p.x * 10}
                y={p.z * 10}
                width={9.8}
                height={9.8}
                fill={"#" + color(p, layer).getHexString()}
              >
                <title>
                  {p.i} · {num(p.people)}
                </title>
              </rect>
              {p.site && (
                <circle
                  cx={5 + p.x * 10}
                  cy={5 + p.z * 10}
                  r={3}
                  fill={p.failed ? "#ff4559" : "#ffcb72"}
                />
              )}
            </g>
          ))}
        </svg>
      )}
    </div>
  );
}
export default function City({
  code,
  pick,
}: {
  code: Code;
  pick: (v: Code) => void;
}) {
  const t = useT(),
    [year, date] = useState(2020),
    [load, change] = useState(110),
    [outage, cut] = useState(2),
    [sites, build] = useState(2),
    [layer, choose] = useState(0),
    [flat, map] = useState(false),
    [animate, motion] = useState(
      !matchMedia("(prefers-reduced-motion: reduce)").matches,
    ),
    [play, start] = useState(false);
  useEffect(() => {
    if (play) {
      const i = setInterval(
        () => date((v) => (v === 2020 ? 2010 : v + 1)),
        1250,
      );
      return () => clearInterval(i);
    }
  }, [play]);
  const city = useMemo(
    () => spatial(code, year, load, outage, sites),
    [code, year, load, outage, sites],
  );
  return (
    <>
      <section className="card">
        <div className="flex5">
          <Country code={code} onChange={pick} />
          <a href={"#universe?market=" + code}>
            {t("Network universe", "عالم الشبكات")} ↗
          </a>
          <strong>
            {cities[code]} · {year}
          </strong>
          <button onClick={() => map(!flat)}>{flat ? "3D" : "2D"}</button>
          <button onClick={() => motion(!animate)}>
            {animate
              ? t("Pause traffic", "إيقاف الحركة")
              : t("Animate", "تشغيل")}
          </button>
        </div>
        <div className="flex5">
          {[
            t("Population", "السكان"),
            t("Night lights", "الإضاءة الليلية"),
            t("Elevation", "الارتفاع"),
            t("Unserved load", "العجز"),
            t("Population gain", "النمو السكاني"),
          ].map((k, i) => (
            <button
              key={k}
              className={layer === i ? "primary" : ""}
              onClick={() => choose(i)}
            >
              {k}
            </button>
          ))}
        </div>
        <World city={city} layer={layer} flat={flat} animate={animate} />
        <small>
          {t(
            "Drag to orbit · scroll to zoom · amber sites are active · red sites are offline. Buildings, links, loads and sites are simulated. Brighter cells indicate higher values.",
            "اسحب للتدوير ومرر للتكبير. الذهبي نشط والأحمر متوقف. المباني والروابط والأحمال والمواقع محاكاة.",
          )}
        </small>
        <Stats
          values={[
            [t("Estimated residents", "السكان تقديرياً"), compact(city.pop)],
            [t("Before failure", "قبل العطل"), pct(city.before / city.load)],
            [t("After outage", "بعد العطل"), pct(city.impaired / city.load)],
            [t("After expansion", "بعد التوسع"), pct(city.after / city.load)],
          ]}
        />
        <div className="flex5">
          <button onClick={() => start(!play)}>
            {play
              ? t("Pause timeline", "إيقاف الزمن")
              : t("Play timeline", "تشغيل الزمن")}
          </button>
          <Slider
            label={t("Year", "السنة")}
            min={2010}
            max={2020}
            v={year}
            set={date}
          />
          <Slider
            label={t("Demand %", "الطلب %")}
            min={40}
            max={200}
            v={load}
            set={change}
          />
          <Slider
            label={t("Outages", "الأعطال")}
            max={10}
            v={outage}
            set={cut}
          />
          <Slider
            label={t("New sites", "مواقع جديدة")}
            max={16}
            v={sites}
            set={build}
          />
        </div>
        <p>
          {t("Population clustering", "التجمع السكاني")} · Moran’s I{" "}
          {city.moran.toFixed(3)} ·{" "}
          {t("Mean distance to a live site", "متوسط المسافة لأقرب موقع نشط")}{" "}
          {num(city.nearest)} km
        </p>
        <button
          onClick={() =>
            download(
              code + "-simulated.csv",
              [
                "grid,people,load,served,site,offline",
                ...city.points.map((p) =>
                  [p.i, p.people, p.load, p.served, p.site, p.failed].join(","),
                ),
              ].join("\n"),
            )
          }
        >
          {t("Export simulation", "تصدير المحاكاة")}
        </button>
        <p>
          {t(
            "Each tile represents roughly 3 × 3 km. The 14 base sites and additions target the largest remaining demand within about 7 km. A site serves up to 35,000 units. The grid shows a city window, not municipal totals.",
            "كل خلية نحو ٣ × ٣ كم. تختار المحاكاة المواقع حسب الطلب المتبقي. ليست الأرقام إجمالي المدينة.",
          )}
        </p>
        <small>
          <a href="https://www.worldpop.org/">WorldPop</a> 2010 ↔ 2020 ·{" "}
          {t(
            "scaled to national population, interpolated between years",
            "تعديل حسب إجمالي السكان والاستيفاء بين السنوات",
          )}{" "}
          · NASA GIBS VIIRS 2012 ·{" "}
          <a href="https://registry.opendata.aws/terrain-tiles/">
            Terrain Tiles
          </a>{" "}
          ·{" "}
          <a href="https://github.com/MODRIC1009/Telecom-Churn-Prediction/blob/main/docs/V6.md">
            {t("Sources and limitations", "المصادر والقيود")}
          </a>
        </small>
      </section>
    </>
  );
}
