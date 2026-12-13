import torch
CHECKPOINT='/workspace/j700qtcgrg/CMMT/checkpoints/sam2.1_hiera_large.pt'
def amp(): return torch.autocast('cuda', dtype=torch.bfloat16)
class Teacher:
    """Frozen Base+ and the two reads that are compared."""

    def __init__(self, device):
        from sam2.build_sam import build_sam2_video_predictor
        self.base = build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_l.yaml', CHECKPOINT, device='cuda')
        self.base.eval().requires_grad_(False)
        self.device = device
        with amp(), torch.no_grad():
            reference = torch.empty((1, 64, 64, 64), device=device, dtype=torch.bfloat16)
            self.position = self.base.memory_encoder.position_encoding(reference).to(torch.bfloat16)[0:1].clone()

    def image(self, image):
        with torch.no_grad(), amp():
            vision = self.base.forward_image(image[None].to(self.device, non_blocking=True))
            _, feats, pos, sizes = self.base._prepare_backbone_features(vision)
        return feats, pos, sizes

    def read(self, view, item, spatial, pointer, alone=False):
        """Base+'s memory-conditioned feature and masks for this image, with these records."""
        feats, pos, sizes = view
        history = dict(cond_frame_outputs={}, non_cond_frame_outputs={})
        for k, frame in enumerate(item['frames']):
            if alone and not item['cond'][k]:
                continue
            key = 'cond_frame_outputs' if item['cond'][k] else 'non_cond_frame_outputs'
            history[key][int(frame)] = dict(maskmem_features=spatial[k][None], maskmem_pos_enc=[self.position], obj_ptr=pointer[k][None])
        base = self.base
        with amp():
            pix = base._prepare_memory_conditioned_features(
                frame_idx=item['switch'] + (item['offset'] if alone else 1), is_init_cond_frame=False, current_vision_feats=feats[-1:], current_vision_pos_embeds=pos[-1:],
                feat_sizes=sizes[-1:], output_dict=history, num_frames=item['count'])
            high = [x.permute(1, 2, 0).view(x.size(1), x.size(2), *s) for x, s in zip(feats[:-1], sizes[:-1])]
            out = base._forward_sam_heads(backbone_features=pix, point_inputs=None, mask_inputs=None, high_res_features=high,
                                          multimask_output=base._use_multimask(False, None))
        return pix.float(), out


