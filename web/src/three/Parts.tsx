import { RoundedBox } from "@react-three/drei";
import { useMemo } from "react";
import * as THREE from "three";
import type { Meta, Part } from "../api";
import { finishFor } from "./util";

export function PartMesh({ part, meta, local }: { part: Part; meta?: Meta; local?: boolean }) {
  const f = finishFor(part);
  const h = meta ? (meta.grid.size - 1) / 2 : 0;
  const pos: [number, number, number] = local ? [0, 0, 0] : [part.cx - h, part.base + part.thickness / 2, part.cy - h];
  const mat = <meshStandardMaterial color={f.color} metalness={f.metalness} roughness={f.roughness} envMapIntensity={1.1} />;
  if (part.kind === "blob" && part.outline) {
    return <BlobMesh part={part} pos={pos} mat={mat} />;
  }
  if (part.kind === "disc") {
    return (
      <group position={pos}>
        <mesh castShadow receiveShadow>
          <cylinderGeometry args={[part.length / 2, part.length / 2, part.thickness, 48]} />
          {mat}
        </mesh>
        {/* üst yüzde işleme izi */}
        <mesh position={[0, part.thickness / 2 + 0.01, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[part.length * 0.16, part.length * 0.2, 40]} />
          <meshStandardMaterial color="#000" transparent opacity={0.22} />
        </mesh>
      </group>
    );
  }
  return (
    <group position={pos} rotation={[0, -part.angle, 0]}>
      <RoundedBox args={[part.length, part.thickness, part.width]} radius={Math.min(0.35, part.thickness * 0.18)} smoothness={3} castShadow receiveShadow>
        {mat}
      </RoundedBox>
    </group>
  );
}

/** Şekilsiz parça: kenar çokgeninin yukarı doğru, kenarları yumuşatılmış ekstrüzyonu. */
function BlobMesh({ part, pos, mat }: { part: Part; pos: [number, number, number]; mat: JSX.Element }) {
  const geom = useMemo(() => {
    const pts = part.outline!;
    const shape = new THREE.Shape(pts.map(([dx, dy]) => new THREE.Vector2(dx, -dy)));
    const bevel = Math.min(0.3, part.thickness * 0.2);
    const g = new THREE.ExtrudeGeometry(shape, {
      depth: Math.max(0.05, part.thickness - 2 * bevel), bevelEnabled: true, bevelThickness: bevel,
      bevelSize: bevel * 0.8, bevelOffset: -bevel * 0.8, bevelSegments: 2, curveSegments: 4,
    });
    g.rotateX(-Math.PI / 2);                   // şekil düzlemi yatay, ekstrüzyon yukarı
    g.translate(0, bevel - part.thickness / 2, 0);
    g.computeVertexNormals();
    return g;
  }, [part.outline, part.thickness]);
  return (
    <mesh geometry={geom} position={pos} castShadow receiveShadow>
      {mat}
    </mesh>
  );
}
