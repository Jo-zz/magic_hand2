import { useState, useEffect, useRef, Suspense, useMemo } from "react";
import { createRoot } from "react-dom/client";
import * as THREE from "three";
import { Canvas, useFrame } from "@react-three/fiber";
import { OrbitControls, Stars, PerspectiveCamera } from "@react-three/drei";
import { EffectComposer, Bloom, Vignette } from "@react-three/postprocessing";
import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";

// --- Configuration ---
const TREE_HEIGHT = 16;
const TREE_RADIUS = 7;

// Increased speeds for "Rapid" effect as requested
const EXPLOSION_SPEED = 0.20; 
const RETURN_SPEED = 0.12;

// Particle Counts
const COUNT_LEAVES = 12000;
const COUNT_RIBBON = 1200;    

// Decoration Counts
const DECO_COUNT = 180; 

// Colors
const LEAF_COLORS = ["#022c22", "#14532d", "#166534", "#15803d", "#064e3b", "#065f46"];
const RIBBON_COLOR_HEX = "#ffffff"; 

// --- Helper Math ---
const randomRange = (min: number, max: number) => Math.random() * (max - min) + min;

const getDistance = (p1: {x:number, y:number}, p2: {x:number, y:number}) => {
    return Math.hypot(p1.x - p2.x, p1.y - p2.y);
};

// Check if finger tip is further from wrist(0) than its knuckle(pip)
const isFingerExtended = (landmarks: any[], tipIdx: number, pipIdx: number) => {
    return getDistance(landmarks[0], landmarks[tipIdx]) > getDistance(landmarks[0], landmarks[pipIdx]);
};

// --- Components ---

const HandTracker = ({ 
    onUpdateInteraction 
}: { 
    onUpdateInteraction: (factor: number, rotation: number | null) => void 
}) => {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [isCameraActive, setIsCameraActive] = useState(false);
  const [modelLoaded, setModelLoaded] = useState(false);
  const [status, setStatus] = useState("Loading AI...");
  const [gestureText, setGestureText] = useState("Waiting...");
  
  const landmarkerRef = useRef<HandLandmarker | null>(null);
  const reqIdRef = useRef<number>(0);

  useEffect(() => {
    let isMounted = true;
    const init = async () => {
        try {
            const vision = await FilesetResolver.forVisionTasks(
                "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.9/wasm"
            );
            
            if (!isMounted) return;

            const landmarker = await HandLandmarker.createFromOptions(vision, {
                baseOptions: {
                    modelAssetPath: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
                    delegate: "GPU"
                },
                runningMode: "VIDEO",
                numHands: 1
            });
            
            if (isMounted) {
                landmarkerRef.current = landmarker;
                setModelLoaded(true);
                setStatus("Ready");
            }
        } catch (e) {
            console.error("MediaPipe Init Error:", e);
            if (isMounted) setStatus("Error: AI Model Failed");
        }
    };
    init();
    return () => { isMounted = false; };
  }, []);

  const drawSkeleton = (ctx: CanvasRenderingContext2D, landmarks: any[], width: number, height: number, isOpen: boolean) => {
      ctx.clearRect(0, 0, width, height);
      ctx.lineWidth = 2;
      ctx.strokeStyle = isOpen ? "#34d399" : "#f87171"; // Green if open, Red if closed
      ctx.fillStyle = isOpen ? "#34d399" : "#f87171";

      const connections = [
          [0,1,2,3,4], // Thumb
          [0,5,6,7,8], // Index
          [0,9,10,11,12], // Middle
          [0,13,14,15,16], // Ring
          [0,17,18,19,20] // Pinky
      ];

      // Draw Lines
      connections.forEach(row => {
          ctx.beginPath();
          row.forEach((idx, i) => {
              const x = (1 - landmarks[idx].x) * width; // Mirror X
              const y = landmarks[idx].y * height;
              if (i === 0) ctx.moveTo(x, y);
              else ctx.lineTo(x, y);
          });
          ctx.stroke();
      });

      // Draw Points
      landmarks.forEach((p: any) => {
          const x = (1 - p.x) * width;
          const y = p.y * height;
          ctx.beginPath();
          ctx.arc(x, y, 3, 0, 2 * Math.PI);
          ctx.fill();
      });
  };

  const predict = () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    
    if (video && landmarkerRef.current && canvas && video.readyState >= 2) {
        if (video.videoWidth > 0 && video.videoHeight > 0) {
            try {
                if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
                    canvas.width = video.videoWidth;
                    canvas.height = video.videoHeight;
                }

                const startTimeMs = performance.now();
                const result = landmarkerRef.current.detectForVideo(video, startTimeMs);
                
                const ctx = canvas.getContext('2d');
                if (ctx && result.landmarks && result.landmarks.length > 0) {
                    const hand = result.landmarks[0];

                    // Check extended fingers
                    const extendedFingers = [
                        isFingerExtended(hand, 8, 6),
                        isFingerExtended(hand, 12, 10),
                        isFingerExtended(hand, 16, 14),
                        isFingerExtended(hand, 20, 18)
                    ].filter(Boolean).length;
                    
                    const thumbExtended = isFingerExtended(hand, 4, 2);
                    const totalExtended = extendedFingers + (thumbExtended ? 1 : 0);

                    // Determine Explosion State
                    let targetFactor = 0;
                    let text = "Neutral";
                    let isOpen = false;

                    if (totalExtended >= 4) {
                        targetFactor = 1; // Explode
                        text = "Open Palm (Explode)";
                        isOpen = true;
                    } else if (totalExtended <= 2) {
                        targetFactor = 0; // Reset
                        text = "Fist (Rotate)";
                        isOpen = false;
                    } else {
                        targetFactor = 0;
                        text = "Fist (Rotate)";
                    }

                    // Determine Rotation based on X position
                    // hand[0].x is wrist position (0 to 1). 
                    // 0 is left (in image space), 1 is right.
                    // Because video is mirrored in UI, we need to map intuitively.
                    // Let's map 0..1 to -2..2 radians
                    const xPos = hand[0].x;
                    const rotation = (0.5 - xPos) * 5; // Sensitivity 5

                    onUpdateInteraction(targetFactor, rotation);
                    setGestureText(text);

                    // Visualize
                    drawSkeleton(ctx, hand, canvas.width, canvas.height, isOpen);

                } else if (ctx) {
                    ctx.clearRect(0, 0, canvas.width, canvas.height);
                    onUpdateInteraction(0, null); // Null means auto-rotate
                    setGestureText("No Hand Detected");
                }
            } catch (err) {
                // Ignore transient errors
            }
        }
    }
    reqIdRef.current = requestAnimationFrame(predict);
  };

  const startCamera = async () => {
    if (!landmarkerRef.current) return;
    setIsCameraActive(true);
    setStatus("Starting Camera...");

    try {
        const stream = await navigator.mediaDevices.getUserMedia({ 
            video: { 
                width: { ideal: 640 }, 
                height: { ideal: 480 },
                frameRate: { ideal: 30 }
            } 
        });
        
        if (videoRef.current) {
            videoRef.current.srcObject = stream;
        }
    } catch (err) {
        console.error("Camera denied:", err);
        setStatus("Error: Camera Denied.");
        setIsCameraActive(false);
    }
  };

  const handleCanPlay = () => {
      if (videoRef.current) {
          videoRef.current.play();
          setStatus("Active");
          if (!reqIdRef.current) {
             reqIdRef.current = requestAnimationFrame(predict);
          }
      }
  };

  useEffect(() => {
      return () => {
          if (reqIdRef.current) cancelAnimationFrame(reqIdRef.current);
          if (videoRef.current && videoRef.current.srcObject) {
               const tracks = (videoRef.current.srcObject as MediaStream).getTracks();
               tracks.forEach(t => t.stop());
          }
      };
  }, []);

  return (
    <div className="absolute bottom-4 left-4 z-50 p-4 bg-slate-900/90 backdrop-blur border border-emerald-500/30 rounded-lg max-w-sm shadow-2xl transition-all duration-300">
        {!isCameraActive ? (
            <div className="text-center">
                <p className="text-emerald-100 mb-3 font-sans text-sm font-medium tracking-wide">
                    {modelLoaded ? "Use gestures to control the tree!" : status}
                </p>
                <button 
                    onClick={startCamera} 
                    disabled={!modelLoaded}
                    className={`px-6 py-2 font-bold rounded shadow-lg transition-all font-sans text-sm text-white
                        ${modelLoaded 
                            ? "bg-gradient-to-r from-emerald-700 to-emerald-500 hover:from-emerald-600 hover:to-emerald-400 shadow-emerald-900/50" 
                            : "bg-slate-700 cursor-wait opacity-50"}`}
                >
                    {modelLoaded ? "Start Magic" : "Wait..."}
                </button>
            </div>
        ) : (
             <div className="flex items-center gap-4">
                 <div className="relative w-32 h-24 bg-black rounded-lg overflow-hidden border-2 border-emerald-500/50 shadow-inner group">
                    <video 
                        ref={videoRef} 
                        autoPlay
                        playsInline
                        muted
                        onCanPlay={handleCanPlay}
                        className="absolute w-full h-full object-cover transform scale-x-[-1] opacity-40 group-hover:opacity-60 transition-opacity" 
                    />
                    <canvas 
                        ref={canvasRef}
                        className="absolute top-0 left-0 w-full h-full object-cover pointer-events-none"
                    />
                 </div>
                 <div>
                    <div className="flex items-center gap-2 mb-1">
                        <span className={`w-2 h-2 rounded-full animate-pulse ${gestureText.includes("Open") ? "bg-emerald-400 shadow-[0_0_8px_#34d399]" : "bg-red-400"}`}></span>
                        <p className={`text-sm font-bold font-sans transition-colors duration-300 ${gestureText.includes("Open") ? "text-emerald-300" : "text-slate-300"}`}>
                            {gestureText}
                        </p>
                    </div>
                    <p className="text-[10px] text-slate-400 font-sans leading-tight mt-1">
                        <strong className="text-emerald-400">Open Palm</strong> to Explode<br/>
                        <strong className="text-red-400">Fist + Move</strong> to Rotate
                    </p>
                 </div>
             </div>
        )}
    </div>
  );
};

// --- Particle System (Leaves & Ribbon) ---

const TreeParticles = ({ targetFactor }: { targetFactor: number }) => {
  const meshRef = useRef<THREE.Points>(null);
  
  const { initialPositions, explodedPositions, colors, sizes } = useMemo(() => {
    const total = COUNT_LEAVES + COUNT_RIBBON;
    const posInit = new Float32Array(total * 3);
    const posExp = new Float32Array(total * 3);
    const col = new Float32Array(total * 3);
    const siz = new Float32Array(total);
    
    let idx = 0;

    // 1. Leaves (Dense Dark Green Cone)
    for (let i = 0; i < COUNT_LEAVES; i++) {
        const y = Math.random() * TREE_HEIGHT;
        const radiusAtY = TREE_RADIUS * (1 - y / TREE_HEIGHT);
        const r = Math.pow(Math.random(), 0.3) * radiusAtY; 
        const theta = Math.random() * Math.PI * 2;
        
        const x = r * Math.cos(theta);
        const z = r * Math.sin(theta);
        
        posInit[idx * 3] = x;
        posInit[idx * 3 + 1] = y - TREE_HEIGHT / 2;
        posInit[idx * 3 + 2] = z;

        // Galaxy Explosion
        const expR = randomRange(20, 50);
        const expTheta = Math.random() * Math.PI * 2;
        const expPhi = Math.acos(2 * Math.random() - 1);
        posExp[idx * 3] = expR * Math.sin(expPhi) * Math.cos(expTheta);
        posExp[idx * 3 + 1] = expR * Math.sin(expPhi) * Math.sin(expTheta);
        posExp[idx * 3 + 2] = expR * Math.cos(expPhi);

        // Color - Dark Greens
        const c = new THREE.Color(LEAF_COLORS[Math.floor(Math.random() * LEAF_COLORS.length)]);
        c.multiplyScalar(randomRange(0.8, 1.2));
        col[idx * 3] = c.r;
        col[idx * 3 + 1] = c.g;
        col[idx * 3 + 2] = c.b;

        // INCREASED SIZE: Make leaves bigger for lushness
        siz[idx] = randomRange(0.25, 0.45); 
        idx++;
    }

    // 2. Ribbon (White, Larger)
    const ribbonColor = new THREE.Color(RIBBON_COLOR_HEX);
    for (let i = 0; i < COUNT_RIBBON; i++) {
        const t = i / COUNT_RIBBON;
        const y = t * TREE_HEIGHT;
        const radiusAtY = (TREE_RADIUS * (1 - y / TREE_HEIGHT)) + 0.3; 
        const spirals = 9.5; 
        const theta = t * Math.PI * 2 * spirals;
        
        posInit[idx * 3] = radiusAtY * Math.cos(theta);
        posInit[idx * 3 + 1] = y - TREE_HEIGHT / 2;
        posInit[idx * 3 + 2] = radiusAtY * Math.sin(theta);

        // Exploded
        const expR = randomRange(25, 45);
        posExp[idx * 3] = expR * Math.cos(theta);
        posExp[idx * 3 + 1] = (t - 0.5) * 5; 
        posExp[idx * 3 + 2] = expR * Math.sin(theta);

        // Color - Pure White
        const intensity = 3.0; 
        col[idx * 3] = ribbonColor.r * intensity; 
        col[idx * 3 + 1] = ribbonColor.g * intensity;
        col[idx * 3 + 2] = ribbonColor.b * intensity;
        
        // Ribbon size relative to leaves
        siz[idx] = 0.5; 
        idx++;
    }

    return { initialPositions: posInit, explodedPositions: posExp, colors: col, sizes: siz };
  }, []);

  const currentPositions = useMemo(() => new Float32Array(initialPositions), [initialPositions]);

  useFrame(() => {
    if (!meshRef.current) return;
    const count = currentPositions.length / 3;
    // Dynamic Speed Adjustment
    const speed = targetFactor > 0.1 ? EXPLOSION_SPEED : RETURN_SPEED;

    for (let i = 0; i < count; i++) {
        const ix = i * 3;
        const iy = i * 3 + 1;
        const iz = i * 3 + 2;

        const tx = initialPositions[ix] + (explodedPositions[ix] - initialPositions[ix]) * targetFactor;
        const ty = initialPositions[iy] + (explodedPositions[iy] - initialPositions[iy]) * targetFactor;
        const tz = initialPositions[iz] + (explodedPositions[iz] - initialPositions[iz]) * targetFactor;

        currentPositions[ix] += (tx - currentPositions[ix]) * speed;
        currentPositions[iy] += (ty - currentPositions[iy]) * speed;
        currentPositions[iz] += (tz - currentPositions[iz]) * speed;
    }

    meshRef.current.geometry.attributes.position.needsUpdate = true;
  });

  return (
    <points ref={meshRef}>
        <bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[currentPositions, 3]} />
        <bufferAttribute attach="attributes-color" args={[colors, 3]} />
        <bufferAttribute attach="attributes-size" args={[sizes, 1]} />
        </bufferGeometry>
        <pointsMaterial 
            vertexColors 
            size={0.5} 
            sizeAttenuation={true} 
            transparent={true}
            opacity={0.9} 
            blending={THREE.NormalBlending}
            depthWrite={false}
        />
    </points>
  );
};

// --- Complex Decorations System ---

// 1. Gift Box: Cube with Ribbon Cross
const GiftDecoration = () => (
    <group scale={0.4}>
        <mesh>
            <boxGeometry args={[1, 1, 1]} />
            <meshStandardMaterial color="#dc2626" roughness={0.3} />
        </mesh>
        <mesh scale={[1.05, 1.05, 0.2]}>
            <boxGeometry args={[1, 1, 1]} />
            <meshStandardMaterial color="#fbbf24" metalness={0.8} roughness={0.2} />
        </mesh>
        <mesh scale={[0.2, 1.05, 1.05]}>
            <boxGeometry args={[1, 1, 1]} />
            <meshStandardMaterial color="#fbbf24" metalness={0.8} roughness={0.2} />
        </mesh>
    </group>
);

// 2. Santa Hat: Cone + White Torus + White Sphere
const HatDecoration = () => (
    <group scale={0.4} rotation={[0.2, 0, 0]}>
        {/* Red Hat */}
        <mesh position={[0, 0.5, 0]}>
            <coneGeometry args={[0.6, 1.2, 32]} />
            <meshStandardMaterial color="#dc2626" />
        </mesh>
        {/* White Brim */}
        <mesh position={[0, -0.1, 0]} rotation={[Math.PI/2, 0, 0]}>
            <torusGeometry args={[0.6, 0.2, 16, 32]} />
            <meshStandardMaterial color="#f8fafc" roughness={0.9} />
        </mesh>
        {/* Pom Pom */}
        <mesh position={[0, 1.1, 0]}>
            <sphereGeometry args={[0.2, 16, 16]} />
            <meshStandardMaterial color="#f8fafc" roughness={0.9} />
        </mesh>
    </group>
);

// 3. Candy Cane
const CaneDecoration = () => (
    <group scale={0.4}>
        <mesh position={[0, 0.5, 0]} rotation={[0, 0, 0]}>
            <torusGeometry args={[0.3, 0.1, 8, 16, Math.PI]} />
            <meshStandardMaterial color="#ffffff" emissive="#ff0000" emissiveIntensity={0.2} />
        </mesh>
        <mesh position={[0.3, 0, 0]}>
            <cylinderGeometry args={[0.1, 0.1, 1, 8]} />
            <meshStandardMaterial color="#ffffff" />
        </mesh>
        <mesh position={[0.3, 0, 0]}>
             <cylinderGeometry args={[0.105, 0.105, 0.2, 8]} />
             <meshStandardMaterial color="#dc2626" />
        </mesh>
        <mesh position={[0.3, 0.3, 0]}>
             <cylinderGeometry args={[0.105, 0.105, 0.2, 8]} />
             <meshStandardMaterial color="#dc2626" />
        </mesh>
        <mesh position={[0.3, -0.3, 0]}>
             <cylinderGeometry args={[0.105, 0.105, 0.2, 8]} />
             <meshStandardMaterial color="#dc2626" />
        </mesh>
    </group>
);

// 4. Detailed Bauble
const BaubleDecoration = () => (
    <group scale={0.4}>
        <mesh>
            <sphereGeometry args={[0.8, 24, 24]} />
            <meshStandardMaterial color="#991b1b" metalness={0.7} roughness={0.1} />
        </mesh>
        <mesh position={[0, 0.7, 0]}>
            <cylinderGeometry args={[0.15, 0.15, 0.3, 16]} />
            <meshStandardMaterial color="#fbbf24" metalness={1} roughness={0.2} />
        </mesh>
        <mesh position={[0, 0.9, 0]} rotation={[0, Math.PI/2, 0]}>
            <torusGeometry args={[0.1, 0.02, 8, 16]} />
            <meshStandardMaterial color="#fbbf24" />
        </mesh>
    </group>
);

// 5. NEW: Christmas Sock / Stocking
const SockDecoration = () => (
    <group scale={0.4}>
       {/* Leg */}
       <mesh position={[0, 0.4, 0]}> 
          <capsuleGeometry args={[0.25, 0.6, 4, 8]} />
          <meshStandardMaterial color="#ef4444" />
       </mesh>
       {/* Foot */}
       <mesh position={[0.3, 0.1, 0]} rotation={[0, 0, -Math.PI/3]}> 
          <capsuleGeometry args={[0.26, 0.5, 4, 8]} />
          <meshStandardMaterial color="#ef4444" />
       </mesh>
       {/* Cuff */}
       <mesh position={[0, 0.8, 0]}> 
           <cylinderGeometry args={[0.3, 0.3, 0.2]} />
           <meshStandardMaterial color="#ffffff" roughness={1} />
       </mesh>
    </group>
);

// 6. NEW: Golden Bow
const BowDecoration = () => (
    <group scale={0.4}>
       <mesh position={[-0.35, 0, 0]} rotation={[0, 0, Math.PI/2.5]}>
          <coneGeometry args={[0.3, 0.8, 16]} />
          <meshStandardMaterial color="#fbbf24" metalness={0.6} roughness={0.3} />
       </mesh>
        <mesh position={[0.35, 0, 0]} rotation={[0, 0, -Math.PI/2.5]}>
          <coneGeometry args={[0.3, 0.8, 16]} />
          <meshStandardMaterial color="#fbbf24" metalness={0.6} roughness={0.3} />
       </mesh>
       <mesh>
          <sphereGeometry args={[0.2]} />
          <meshStandardMaterial color="#dc2626" />
       </mesh>
    </group>
);

const ComplexDecorationSystem = ({ targetFactor }: { targetFactor: number }) => {
    // Generate static data once
    const items = useMemo(() => {
        const _items = [];
        // Added 'sock' and 'bow' to types
        const types = ['gift', 'hat', 'cane', 'bauble', 'sock', 'bow'];
        
        for (let i = 0; i < DECO_COUNT; i++) {
            // Start Position
            const y = Math.random() * TREE_HEIGHT;
            const radiusAtY = TREE_RADIUS * (1 - y / TREE_HEIGHT);
            const r = (0.7 + 0.3 * Math.random()) * radiusAtY; 
            const theta = Math.random() * Math.PI * 2;
            const startPos = new THREE.Vector3(
                r * Math.cos(theta),
                y - TREE_HEIGHT / 2,
                r * Math.sin(theta)
            );

            // End Position (Explosion)
            const expR = randomRange(15, 60);
            const expTheta = Math.random() * Math.PI * 2;
            const expPhi = Math.acos(2 * Math.random() - 1);
            const endPos = new THREE.Vector3(
                expR * Math.sin(expPhi) * Math.cos(expTheta),
                expR * Math.sin(expPhi) * Math.sin(expTheta),
                expR * Math.cos(expPhi)
            );

            // Type
            const type = types[Math.floor(Math.random() * types.length)];
            // Random Rotation
            const rot = [Math.random()*Math.PI, Math.random()*Math.PI, Math.random()*Math.PI];

            _items.push({ id: i, startPos, endPos, type, rot });
        }
        return _items;
    }, []);

    const groupRef = useRef<THREE.Group>(null);
    const currentFactorRef = useRef(0);

    useFrame((state) => {
        if (!groupRef.current) return;
        const time = state.clock.getElapsedTime();

        // Sync speed with particles: EXPLOSION_SPEED if expanding, RETURN_SPEED if returning
        const speed = targetFactor > 0.1 ? EXPLOSION_SPEED : RETURN_SPEED;
        
        // Smoothly interpolate current factor
        currentFactorRef.current += (targetFactor - currentFactorRef.current) * speed;
        const f = currentFactorRef.current;

        // We manually update children positions because they are individual groups
        groupRef.current.children.forEach((child, i) => {
            const item = items[i];
            
            // Lerp Position using smoothed factor f
            child.position.lerpVectors(item.startPos, item.endPos, f);

            // Rotate based on explosion (smoothed)
            const rotSpeed = f > 0.1 ? 2.0 : 0.5;
            child.rotation.x = item.rot[0] + time * rotSpeed * 0.5;
            child.rotation.y = item.rot[1] + time * rotSpeed * 0.5;
            child.rotation.z = item.rot[2] + time * rotSpeed * 0.5;
        });
    });

    return (
        <group ref={groupRef}>
            {items.map((item) => (
                <group key={item.id}>
                    {item.type === 'gift' && <GiftDecoration />}
                    {item.type === 'hat' && <HatDecoration />}
                    {item.type === 'cane' && <CaneDecoration />}
                    {item.type === 'bauble' && <BaubleDecoration />}
                    {item.type === 'sock' && <SockDecoration />}
                    {item.type === 'bow' && <BowDecoration />}
                </group>
            ))}
        </group>
    );
};

// --- Top Star (Cleaned) ---

const TopStar = ({ targetFactor }: { targetFactor: number }) => {
    const ref = useRef<THREE.Group>(null);
    
    useFrame((state) => {
        if (!ref.current) return;
        const time = state.clock.getElapsedTime();
        
        // Hover
        ref.current.position.y = (TREE_HEIGHT / 2) + 0.5 + Math.sin(time * 2) * 0.2;
        // Rotate Star
        ref.current.rotation.y = time * 0.5;
        
        // Explosion Lift - Sync Speed
        const speed = targetFactor > 0.1 ? EXPLOSION_SPEED : RETURN_SPEED;
        const targetY = (TREE_HEIGHT / 2) + 0.5 + (targetFactor * 10);
        
        ref.current.position.y += (targetY - ref.current.position.y) * speed;
    });

    return (
        <group ref={ref}>
             {/* Glowing Core Star */}
             <mesh>
                <icosahedronGeometry args={[0.8, 0]} />
                <meshBasicMaterial color="#fef08a" toneMapped={false} />
             </mesh>
             {/* Core Glow */}
             <mesh scale={1.2}>
                <icosahedronGeometry args={[0.8, 1]} />
                <meshBasicMaterial color="#fcd34d" transparent opacity={0.4} toneMapped={false} />
             </mesh>
             <pointLight intensity={2} color="#fef08a" distance={10} decay={2} />
        </group>
    );
};

// --- Falling Snow ---

const Snow = () => {
    const count = 1000;
    const mesh = useRef<THREE.Points>(null);
    
    const positions = useMemo(() => {
        const pos = new Float32Array(count * 3);
        for(let i=0; i<count; i++) {
            pos[i*3] = randomRange(-40, 40);
            pos[i*3+1] = randomRange(-20, 30);
            pos[i*3+2] = randomRange(-40, 40);
        }
        return pos;
    }, []);

    useFrame(() => {
        if (!mesh.current) return;
        // Scroll Y down
        const positions = mesh.current.geometry.attributes.position.array as Float32Array;
        for(let i=0; i<count; i++) {
            // Speed variance based on index
            const speed = 0.05 + (i % 50) * 0.002;
            positions[i*3+1] -= speed;
            
            // Reset if too low
            if (positions[i*3+1] < -20) {
                positions[i*3+1] = 30;
                positions[i*3] = randomRange(-40, 40); 
                positions[i*3+2] = randomRange(-40, 40);
            }
        }
        mesh.current.geometry.attributes.position.needsUpdate = true;
    });

    return (
        <points ref={mesh}>
            <bufferGeometry>
                <bufferAttribute attach="attributes-position" count={count} array={positions} itemSize={3} />
            </bufferGeometry>
            <pointsMaterial 
                color="white" 
                size={0.15} 
                transparent 
                opacity={0.6} 
                blending={THREE.AdditiveBlending}
                depthWrite={false}
            />
        </points>
    );
};

// --- Scene ---

const Scene = ({ interactionFactor, treeRotation }: { interactionFactor: number, treeRotation: number | null }) => {
    const groupRef = useRef<THREE.Group>(null);
    const rotationVelocityRef = useRef(0.2); // For auto-rotate

    useFrame((_, delta) => {
        if (!groupRef.current) return;

        if (treeRotation !== null) {
            // Manual Control: Lerp to target rotation
            // We use a lerp factor to make it smooth but responsive
            groupRef.current.rotation.y = THREE.MathUtils.lerp(groupRef.current.rotation.y, treeRotation, 0.1);
        } else {
            // Auto Rotate
            groupRef.current.rotation.y += delta * rotationVelocityRef.current;
        }
    });

    return (
        <>
            <OrbitControls 
                enablePan={false} 
                minPolarAngle={Math.PI / 2.5} 
                maxPolarAngle={Math.PI / 1.8}
                enableRotate={treeRotation === null} // Disable mouse rotation if hand is controlling
                maxDistance={45}
                minDistance={15}
            />
            
            <PerspectiveCamera makeDefault position={[0, 4, 32]} fov={50} />
            
            {/* Improved Luxury Lighting */}
            <ambientLight intensity={1.5} color="#fff1f2" />
            <spotLight position={[20, 30, 10]} angle={0.3} penumbra={1} intensity={2.5} color="#fef3c7" />
            <pointLight position={[-10, 5, -10]} intensity={1.5} color="#fecaca" />
            <pointLight position={[10, 10, 10]} intensity={1.0} color="#ffffff" />

            {/* Background Magic */}
            <color attach="background" args={['#020617']} />
            <Stars radius={100} depth={50} count={3000} factor={4} saturation={0} fade speed={1} />
            <Snow />

            {/* Main Content Group - Rotates based on hand */}
            <group ref={groupRef}>
                 <TopStar targetFactor={interactionFactor} />
                 
                 {/* Tree Body & Ribbon */}
                 <TreeParticles targetFactor={interactionFactor} />
                 
                 {/* High-Fidelity Complex Decorations (Replacing InstancedDecorations) */}
                 <ComplexDecorationSystem targetFactor={interactionFactor} />
            </group>

            {/* Post Processing */}
            <EffectComposer enableNormalPass={false}>
                <Bloom luminanceThreshold={0.7} mipmapBlur intensity={1.5} radius={0.5} />
                <Vignette eskil={false} offset={0.1} darkness={0.6} />
            </EffectComposer>
        </>
    );
};

// --- Main App ---

const App = () => {
  const [interactionState, setInteractionState] = useState<{factor: number, rotation: number | null}>({
      factor: 0,
      rotation: null
  });

  const handleUpdate = (factor: number, rotation: number | null) => {
      setInteractionState({ factor, rotation });
  };

  return (
    <>
        <div className="absolute top-0 left-0 w-full p-8 z-10 pointer-events-none select-none">
            <h1 className="text-5xl md:text-7xl font-bold text-center gold-text tracking-wider opacity-90 drop-shadow-lg" style={{ fontFamily: "'Pinyon Script', cursive" }}>
                Merry Christmas
            </h1>
            <p className="text-center text-emerald-200/70 mt-2 font-sans text-sm tracking-[0.3em] uppercase">
                Wish u a nice day
            </p>
        </div>

        <HandTracker onUpdateInteraction={handleUpdate} />

        <Canvas gl={{ antialias: false, toneMapping: THREE.ReinhardToneMapping, toneMappingExposure: 1.5 }} dpr={[1, 2]}>
            <Suspense fallback={null}>
                <Scene interactionFactor={interactionState.factor} treeRotation={interactionState.rotation} />
            </Suspense>
        </Canvas>
    </>
  );
};

const root = createRoot(document.getElementById("root")!);
root.render(<App />);