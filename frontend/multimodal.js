import { FilesetResolver, FaceLandmarker, PoseLandmarker } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.32';
let loading;
const points = a => (a || []).map(({x,y,z})=>({x,y,z}));
export function loadMultimodal(){
  if (!loading) loading=(async()=>{
    const files=await FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.32/wasm');
    const face=await FaceLandmarker.createFromOptions(files,{baseOptions:{modelAssetPath:'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'},runningMode:'VIDEO',numFaces:1});
    try {
      const pose=await PoseLandmarker.createFromOptions(files,{baseOptions:{modelAssetPath:'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task'},runningMode:'VIDEO',numPoses:1});
      let last=-1;
      return {detect(video,now){
        const stamp=Math.max(now,last+1);last=stamp;
        return {face:points(face.detectForVideo(video,stamp).faceLandmarks?.[0]),pose:points(pose.detectForVideo(video,stamp).landmarks?.[0])};
      }};
    } catch(e){face.close();throw e;}
  })().catch(e=>{loading=null;throw e;});
  return loading;
}
