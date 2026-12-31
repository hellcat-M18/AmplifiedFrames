// D3D12 frame-interpolation engine: replays a capture of the WebGPU engine (fg/capture: buffers, bind groups,
// dispatches and the HLSL Tint generated for each WGSL kernel) for one or both eyes on its own queue, plus the
// hand-written passes around it (ingest: ring texture -> planar network input; composite: full-resolution warp
// + blend into an RGBA8 output texture).
//
// One frame (per eye; eyes interleaved dispatch by dispatch):
//   ingest     optionally copy an input texture into ring[e][parity], then downsample prev/cur to the network
//              size (planar f32 img0/img1)
//   pre        IR ops before the network part (nnA)
//   nn         ops nnA..nnB (SPIRE: tinit..flow_grid), or an external runner (runExternalNN, e.g. ORT DirectML)
//   post       the remaining ops (flow fix, mask, up to the network size)
//   composite  full-resolution warp + blend at time alpha into outTex[e]
// GPU timestamps between the parts (readTimes).
//
// Used by vrfgbench (engine/bench) and meant to be linked into the driver. It has no dependency on ONNX
// Runtime, WinRT, the desktop capture or the overlay: those stay in the harness and hook in through the
// virtual functions below. Errors are thrown as std::runtime_error.
#pragma once
#include "common.h"
#include "json.h"
#include "paths.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace af {

std::string readText(const std::string& path);
std::vector<uint8_t> readBin(const std::string& path);

struct EngineConfig {
  std::string cap;                          // capture directory (capture.json, init.bin, shaders/)
  int eyes = 2, texScale = 2;               // texture size = network size * texScale (createTextures)
  int texW = 0, texH = 0;                   // > 0: this texture size instead (any size, e.g. an eye texture)
  std::string queue = "compute", priority = "high";
  std::string nn = "wgsl";                  // "wgsl" replays the network too; anything else = external runner
  bool verify = false;                      // verification run: no feature cache
  bool gis = false, interleave = true, barrierAll = false;
  bool featCache = true;                    // reuse the img1 features of the previous pair as img0 (cachePairs)
  int pairSlots = 1;                        // >1: duplicate composite-read output buffers (flow/mask) for pipelining
  std::string nnFrom = "t47", nnTo = "t70", head = "t70";
  std::vector<std::string> detail{"t3", "t4", "t40", "t41"}, coarse{"t42", "t43", "t44", "t45", "t36", "t37", "t46"};
};

struct BindSlot {
  int binding;
  char kind;  // 'b' cbv, 't' srv, 'u' uav
};
struct Pipe {
  std::vector<BindSlot> slots;
  ComPtr<ID3D12RootSignature> rs;
  ComPtr<ID3D12PipelineState> pso;
};
struct Entry {
  int binding, buf;
  uint64_t offset, size;
};
struct Step {
  int pipe, group, op;
  UINT wg[3];
  bool img0Only = false;  // computes img0 features only: skipped when the feature cache is on
};
struct BufInfo {
  uint64_t size;
  std::string label;
  int64_t initOff = -1, initLen = 0;
  bool uav = false, srv = false, cbv = false;
  bool shared() const { return (initOff >= 0 && !uav) || (cbv && !uav && !srv); }
};
/** where a buffer lives for one eye */
struct Place {
  ID3D12Resource* res = nullptr;
  uint64_t off = 0;
  D3D12_GPU_VIRTUAL_ADDRESS va() const { return res->GetGPUVirtualAddress() + off; }
};

class FgEngine {
 public:
  virtual ~FgEngine() = default;

  // ---- setup, in this order: load, createDevice, createBuffers, createPipelines, createTextures, createFrameObjects
  void load();
  /** adapterLuid: the adapter to create the device on (e.g. the one of a D3D11 device); null = the discrete GPU. */
  void createDevice(const LUID* adapterLuid = nullptr);
  /** Instead of createDevice: use a device and queue made by the caller (e.g. the driver's D3D12 stage). */
  void adoptDevice(ID3D12Device* d, ID3D12CommandQueue* queue, D3D12_COMMAND_LIST_TYPE type,
                   ID3D12CommandQueue* compQueue = nullptr);
  void createBuffers();
  void createPipelines();
  /** Ring textures (filled from prevImg/curImg, or a fixed pattern), outTex and the descriptor heap
   *  (8 slots per eye, then extraDescriptors for the caller), as texture set 0, selected. */
  void createTextures(const std::vector<uint8_t>* prevImg, const std::vector<uint8_t>* curImg);
  /** A texture set owned by the caller (e.g. opened from D3D11 shared handles): ring[eye][parity] (read) and
   *  out[eye] (written, UAV-capable), all w x h (any size: the ingest averages over the area that each network
   *  pixel covers, the composite writes w x h), viewed as viewFmt. They are kept in COMMON between frames (each
   *  frame transitions them in and back). Returns the set index for selectSet. */
  int addExternalSet(ID3D12Resource* const ringIn[2][2], ID3D12Resource* const out[2], int w, int h, DXGI_FORMAT viewFmt);
  /** 3-stage fg_vsync external texture set: 3 raw ring slots (ringIn[eye][0..2]) + 2 per-pair warped-prev slots
   *  (pairPrevIn[pair][eye]) + out[eye]. Descriptors cover every (pair, curRing) combination so composite and
   *  network passes never share textures or overwrite in-flight inputs. */
  int addExternalVsyncSet(ID3D12Resource* const ringIn[2][3], ID3D12Resource* const pairPrevIn[2][2],
                          ID3D12Resource* const out[2], int w, int h, DXGI_FORMAT viewFmt);
  /** Makes set i the one that the next frames read and write (heap, ring, outTex, OW, OH). */
  void selectSet(int i);
  void createFrameObjects();

  // ---- per frame
  /** Records and submits one frame (slot s = 0/1, ring parity); ingest=false keeps img0/img1 as they are.
   *  preIngest calls recordPreIngest first. Returns the fence value that marks its completion. */
  double submitFrame(int s, int parity, bool ingest, double* nnCpuMs, bool preIngest = false, float alpha = 0.5f,
                     bool doComposite = true, int pair = 0, int ringIdx = -1);
  /** Re-runs only the composite at a new time alpha (e.g. 0.50, 0.75 for 4x), reusing flow/mask.
   *  Uses the dedicated composite queue (if set) and reads texSets[setIdx] when setIdx >= 0. */
  uint64_t submitCompositeOnly(int slot, int parity, float alpha, int pair = 0, int ringIdx = -1, int setIdx = -1);
  /** The 6 GPU timestamps of slot s (frame start, after ingest, pre, nn, post, composite). */
  void readTimes(int s, uint64_t* ts);

  // ---- recording parts (also used by the harness' profile)
  void recordIngest(ID3D12GraphicsCommandList* c, int parity, bool copyInput = true, int pair = 0, int ringIdx = -1);
  void recordSteps(ID3D12GraphicsCommandList* c, int opLo, int opHi, int pair = 0);
  void recordComposite(ID3D12GraphicsCommandList* c, int parity, float alpha = 0.5f, int pair = 0, int ringIdx = -1,
                       int setIdx = -1);
  void fullBarrier(ID3D12GraphicsCommandList* c);

  // ---- helpers
  int bufByLabelOpt(const std::string& l);
  int bufByLabel(const std::string& l);
  ComPtr<ID3D12GraphicsCommandList> oneShot(ComPtr<ID3D12CommandAllocator>& a);
  void submitWait(ID3D12GraphicsCommandList* c, int caller = __builtin_LINE());
  ComPtr<ID3D12Resource> tex2d(UINT w, UINT h, DXGI_FORMAT f, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st,
                               D3D12_HEAP_FLAGS hf = D3D12_HEAP_FLAG_NONE);
  void uploadTex(ID3D12Resource* t, const std::vector<uint8_t>& rgba, UINT w, UINT h);
  std::vector<uint8_t> readTex(ID3D12Resource* t, UINT w, UINT h, D3D12_RESOURCE_STATES st);
  void uploadBuf(const Place& pl, const void* d, size_t n);
  std::vector<float> readBuf(const Place& pl, size_t n, D3D12_RESOURCE_STATES st = D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  ComPtr<ID3D12RootSignature> rootSig(const std::vector<D3D12_ROOT_PARAMETER>& ps, const D3D12_STATIC_SAMPLER_DESC* ss = nullptr);
  ComPtr<ID3D12PipelineState> computePso(ID3D12RootSignature* rs, const std::string& src);
  D3D12_GPU_DESCRIPTOR_HANDLE gpuDesc(int e, int i);
  /** The fixed pattern the textures start with when no image is given (OW x OH RGBA8). */
  std::vector<uint8_t> defaultImage() const;

  // ---- hooks for the harness
  /** Recorded at the start of a frame submitted with preIngest (e.g. a desktop capture into the input texture). */
  virtual void recordPreIngest(ID3D12GraphicsCommandList*) {}
  /** Runs the network part when externalNN is set; the pre part has been submitted on q at this point. */
  virtual void runExternalNN() {}

  // ---- state (public: the harness reads and records with it)
  EngineConfig cfg;
  bool externalNN = false;     // the network part runs in runExternalNN (grp[] holds its inputs/outputs)
  UINT extraDescriptors = 0;   // descriptor heap slots after the per-eye blocks, for the caller
  ID3D12Resource* ingestSrc[2] = {};  // copied into ring[e][parity] by recordIngest (null: no copy)

  Json cap;
  std::vector<uint8_t> blob;
  int W = 0, H = 0, OW = 0, OH = 0;
  float rule = 0;
  std::vector<BufInfo> bufs;
  std::vector<std::vector<Entry>> groups;
  std::vector<Step> steps;
  std::vector<std::pair<int, int>> cachePairs;  // [img1 buffer, img0 buffer] copied before the network (feature cache)
  bool cacheOn = false;
  ComPtr<ID3D12RootSignature> rsCopy;
  ComPtr<ID3D12PipelineState> psoCopy;
  std::map<int, Pipe> pipes;
  int nnA = -1, nnB = -1;  // IR op range for nn_ms (SPIRE: tinit..flow_grid, U-Net: nnFrom..nnTo, RIFE: whole model)
  bool isSpire = false;
  bool isRegion = false;
  std::map<int, std::string> opLabel;  // first IR op of a fused group (capture step "label") -> group name

  ComPtr<ID3D12Device> dev;
  ComPtr<ID3D12CommandQueue> q, compQ;
  D3D12_COMMAND_LIST_TYPE qtype = D3D12_COMMAND_LIST_TYPE_COMPUTE;
  std::unique_ptr<Fence> fence, compFence;
  std::unique_ptr<Dxc> dxc;

  std::vector<ComPtr<ID3D12Resource>> owned;
  ComPtr<ID3D12Resource> constRes;
  std::vector<std::vector<Place>> place;               // [eye][buf] (pair 0)
  std::vector<std::vector<std::vector<Place>>> pairPlace;  // [pair][eye][buf] for duplicated composite outputs
  ComPtr<ID3D12Resource> grp[3];          // externalNN: detail, coarse, head (both eyes)
  uint64_t grpEye[3] = {0, 0, 0};         // bytes per eye

  // the selected texture set (see selectSet)
  ComPtr<ID3D12Resource> ring[2][2], outTex[2];
  ComPtr<ID3D12DescriptorHeap> heap;
  bool externalTex = false;  // the selected set is external: COMMON between frames
  struct TexSet {
    ComPtr<ID3D12DescriptorHeap> heap;
    ComPtr<ID3D12Resource> ring[2][2], outTex[2];
    ComPtr<ID3D12Resource> vsRing[2][3], vsPrev[2][2];  // vsync: [eye][ring], [pair][eye]
    int OW = 0, OH = 0;
    bool external = false;
    bool vsync = false;
  };
  std::vector<TexSet> texSets;
  int curSet = -1;
  UINT incr = 0;
  ComPtr<ID3D12RootSignature> rsIngest, rsComp, rsCompRegion;
  ComPtr<ID3D12PipelineState> psoIngest, psoComp, psoCompRegion;

  // per frame slot
  ComPtr<ID3D12CommandAllocator> alloc[2][2], compAlloc[4];
  ComPtr<ID3D12GraphicsCommandList> cl[2], compCl;
  uint64_t compFenceVal[4] = {};
  ComPtr<ID3D12QueryHeap> qh;
  ComPtr<ID3D12Resource> tsRb;

  // barrier tracking: regions written since the last UAV barrier
  struct Region { ID3D12Resource* r; uint64_t a, b; };
  std::vector<Region> dirty;
  int barriers = 0;
  // profile: a timestamp after every dispatch (one frame per submit, serialised)
  bool prof = false;
  ComPtr<ID3D12QueryHeap> pqh;
  std::vector<int> profOps;  // op of each stamped dispatch; -1 ingest, -2 external U-Net, -3 composite, -4 feature copy
  UINT profBase = 0;

 private:
  void checkF16Device();
  const Place& bufPlace(int pair, int e, int b) const;
  void touch(ID3D12GraphicsCommandList* c, const std::vector<Region>& rd, const std::vector<Region>& wr);
  void recordCacheCopy(ID3D12GraphicsCommandList* c);
  void externalBarriers(ID3D12GraphicsCommandList* c, bool in, int pair = 0, int ringIdx = -1, bool needOut = true,
                        int setIdx = -1);
};

}  // namespace af
