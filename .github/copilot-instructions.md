# ComfyUI TTP Toolset - AI Coding Agent Instructions

## Project Overview
This is a ComfyUI custom node package providing advanced image/video processing capabilities for diffusion models (Flux, HunyuanVideo, SD3, LTX). The core functionality focuses on **tile-based upscaling** and **video frame control**.

## Architecture

### Node Registration Pattern
All nodes follow ComfyUI's registration pattern in [__init__.py](__init__.py):
- Import node classes from module files
- Define `NODE_CLASS_MAPPINGS` dict mapping node IDs to classes
- Define `NODE_DISPLAY_NAME_MAPPINGS` for UI labels
- Export both mappings via `__all__`

### Core Node Categories

**Image Tile Processing** ([TTP_toolsets.py](TTP_toolsets.py))
- `TTP_Image_Tile_Batch`: Splits images into overlapping tiles with position tracking
- `TTP_Image_Assy`: Reassembles tiles with gradient blending to avoid seams
- `Tile_imageSize`: Calculates tile dimensions based on image and overlap factors
- `TTP_Expand_And_Mask`: Extends images in multiple directions with masking

**Video Frame Control** ([LTXVFirstLastFrameControl_TTP.py](LTXVFirstLastFrameControl_TTP.py))
- `LTXVContext_TTP`: Video continuation by extracting context from previous video
- `LTXVMiddleFrame_TTP`: Chainable middle frame insertion (uses anytype `"*"`)
- `LTXVFirstLastFrameControl_TTP`: First/last frame control with middle frame fusion

**Conditioning/Sampling** ([TTP_toolsets.py](TTP_toolsets.py))
- `TTP_CoordinateSplitter`: Converts tile positions to conditioning coordinates
- `TTP_condtobatch`: Combines conditioning lists into batches
- `TTP_condsetarea_merge`: Applies regional conditioning using `node_helpers.conditioning_set_values`
- `TeaCacheHunyuanVideoSampler`: Accelerated HunyuanVideo sampler (1.6x-4.4x speedup)

## Critical Implementation Details

### Tensor/PIL Conversion Pattern
Always use these helper functions for consistent image handling:
```python
pil2tensor(image: Image) -> torch.Tensor  # PIL -> [1, H, W, C] float32 0-1
tensor2pil(t: torch.Tensor) -> Image      # Tensor -> PIL RGB
```

### ComfyUI Node API Patterns

**Standard Node Definition:**
```python
class NodeName:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {...}, "optional": {...}}
    
    RETURN_TYPES = ("TYPE1", "TYPE2")
    RETURN_NAMES = ("name1", "name2")
    FUNCTION = "method_name"
    CATEGORY = "TTP/subcategory"
    
    def method_name(self, **kwargs):
        return (output1, output2)
```

**Anytype Support** (for chainable nodes like `LTXVMiddleFrame_TTP`):
- Input: `("*",)` accepts any type
- Output: `("*",)` returns any type
- Use for data passing between custom nodes

**List Processing** (for batch operations):
- `INPUT_IS_LIST = True` enables list inputs
- Used in `TTP_condtobatch` to combine multiple conditionings

### Tile Blending Algorithm
The `TTP_Image_Assy.blend_tiles()` method uses gradient masks for seamless blending:
1. Calculate overlap between adjacent tiles
2. Create gradient mask in overlap region
3. Use `Image.composite()` for smooth transition
4. Handle edge cases when `padding=0` (no blending)

### VAE Encoding for Video Models
LTX video models use 8N+1 frame structure:
- Frame 0 is independent
- Remaining frames compress 8:1 into latent space
- Formula: `latent_frames = ((original_frames - 1) // 8) + 1`
- Reverse: `original_frames = (latent_frames - 1) * 8 + 1`

See `LTXVContext_TTP.apply_context()` for implementation.

### TeaCache Optimization
TeaCache (`TeaCacheHunyuanVideoSampler`) uses relative L1 distance thresholding:
- Monitors modulation input changes between steps
- Skips transformer computation when change < threshold
- Reuses previous residual output
- **Critical**: Must monkey-patch `transformer.forward` with proper cleanup in finally block

```python
# Save original
transformer.original_forward = transformer.forward
# Patch with lambda to bind self correctly
transformer.forward = lambda x, t, ...: self.teacache_forward(transformer, x, t, ...)
try:
    # Run sampling
finally:
    # Always restore
    transformer.forward = transformer.original_forward
    delattr(transformer, 'original_forward')
```

## Conventions & Patterns

### Coordinate System
- All coordinates use **pixel space**: `(x, y, width, height)`
- For conditioning, convert to latent space: `// 8`
- Position tuples: `(left, upper, right, lower)` for PIL crop compatibility

### Strength Parameters
- Range: 0.0 to 1.0
- `1.0` = full strength (e.g., complete frame replacement)
- `0.0` = no effect
- Strength affects `noise_mask`: `mask = 1.0 - strength`

### Memory Management
Video processing code uses explicit memory cleanup:
- `del tensor_name` after use
- In-place operations: `result.mul_()`, `result.add_()`
- Clone tensors when modifying: `samples.clone()`

### Error Handling in Forward Hooks
TeaCache and modulation functions wrap operations in try/except:
- Log errors but allow fallback to original behavior
- Set `should_calc = True` on any exception
- Never crash the sampling process

## Testing Workflows

Example workflows in [examples/](examples/) demonstrate:
- `8mega_pixel_super_upscale_for_flux_ver2.json`: Full tile-based upscaling pipeline
- `HunyuanVideo_teacache_sampler_ttp_fok.json`: TeaCache acceleration setup
- `LTX_2_First_Last_I2V_TTP_v*.json`: Video frame control examples

To test new nodes:
1. Create minimal workflow in ComfyUI
2. Export as JSON to `examples/`
3. Verify node connections and parameter defaults

## Dependencies

ComfyUI internal modules (do not add to requirements):
- `comfy.model_management`: Device/memory handling
- `comfy.utils`: Image upscaling utilities
- `node_helpers`: Conditioning manipulation
- `comfy.ldm.flux.layers`: Timestep embeddings

External (implicit via ComfyUI):
- torch, numpy, PIL, cv2

## Common Pitfalls

1. **Coordinate Division**: Always use `// 8` for latent space, not `/` (float division)
2. **Tensor Devices**: Match device with `tensor.to(device=samples.device)`
3. **Image Modes**: Handle RGBA vs RGB explicitly in expand/mask nodes
4. **Modulation Output**: TeaCache must handle multiple modulation formats (tuple, object with attrs, tensor chunks)
5. **Node ID Strings**: Use snake_case in `NODE_CLASS_MAPPINGS` keys, spaces allowed in display names

## Adding New Nodes

1. Define class with `@classmethod INPUT_TYPES` and `FUNCTION`
2. Add to `NODE_CLASS_MAPPINGS` and `NODE_DISPLAY_NAME_MAPPINGS`
3. Use existing helper functions (`pil2tensor`, `tensor2pil`)
4. Follow `TTP/subcategory` naming for `CATEGORY`
5. Include tooltips in input definitions for complex parameters
6. Create example workflow demonstrating the node
