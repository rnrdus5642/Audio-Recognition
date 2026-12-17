"""Masked, temporally pooled CTC posterior distillation; no added runtime layers."""
import torch
import torch.nn.functional as F


def pooled_probabilities(logits, valid, temperature, width):
    if temperature <= 0 or width < 1 or width % 2 != 1:
        raise ValueError('Positive temperature and odd positive pooling width required')
    probabilities = (logits.float() / temperature).softmax(-1)
    mask = valid.unsqueeze(1).to(probabilities.dtype)
    numerator = F.avg_pool1d(probabilities.transpose(1, 2) * mask, width, stride=1, padding=width // 2)
    denominator = F.avg_pool1d(mask, width, stride=1, padding=width // 2)
    result = (numerator / denominator.clamp_min(1e-12)).transpose(1, 2)
    return result.clamp_min(1e-8)


def posterior_loss(student, teacher, lengths, *, temperature=2., pool_frames=5, foreground_weight=.8):
    """Return the SUM of per-utterance losses, for correctly weighted accumulation.

    KL is teacher -> student. The detached teacher sees the same original audio.
    Neither padded frames nor the number of padded samples changes a loss.
    Blank-dominated regions cannot swamp the teacher's character evidence.
    """
    if student.shape != teacher.shape or student.ndim != 3:
        raise ValueError('Student/teacher must have matching [batch, frames, tokens]')
    if not 0 <= foreground_weight <= 1:
        raise ValueError('Invalid foreground weight')
    lengths = lengths.to(student.device)
    if lengths.numel() != student.shape[0] or bool((lengths < 1).any()) or bool((lengths > student.shape[1]).any()):
        raise ValueError('Invalid true feature lengths')
    valid = torch.arange(student.shape[1], device=student.device)[None] < lengths[:, None]
    q = pooled_probabilities(teacher.detach(), valid, temperature, pool_frames).detach()
    p = pooled_probabilities(student, valid, temperature, pool_frames)
    frame_kl = (q * (q.log() - p.log())).sum(-1).clamp_min(0)
    raw_tokens = teacher.detach().argmax(-1).ne(0) & valid
    foreground = F.max_pool1d(raw_tokens[:, None].float(), pool_frames, stride=1, padding=pool_frames // 2)[:, 0].bool() & valid
    background = valid & ~foreground
    fg_n, bg_n = foreground.sum(-1), background.sum(-1)
    fg = (frame_kl * foreground).sum(-1) / fg_n.clamp_min(1)
    bg = (frame_kl * background).sum(-1) / bg_n.clamp_min(1)
    balanced = foreground_weight * fg + (1 - foreground_weight) * bg
    balanced = torch.where(fg_n == 0, bg, torch.where(bg_n == 0, fg, balanced))
    return balanced.sum() * temperature ** 2
