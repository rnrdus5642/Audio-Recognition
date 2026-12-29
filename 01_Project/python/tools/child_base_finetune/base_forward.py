"""Preserve singleton HuBERT Base GroupNorm behavior in variable-length batches.

The pretrained CNN is frozen. Extract its features at each true waveform length,
then batch the much smaller feature tensors for the trainable transformer. Model
weights and the batch=1 inference/export contract retain their original names.
"""
import torch
from torch.nn.utils.rnn import pad_sequence


def unpadded_hidden(model, batch):
    assert model.config.feat_extract_norm == 'group'
    assert not any(p.requires_grad for p in model.feature_extractor.parameters())
    lengths = batch['samples']
    if len(set(lengths)) == 1:
        features = model.feature_extractor(batch['input_values'][:, :lengths[0]]).transpose(1, 2)
    else:
        extracted = [model.feature_extractor(batch['input_values'][i:i+1, :n]).transpose(1, 2)[0]
                     for i, n in enumerate(lengths)]
        features = pad_sequence(extracted, batch_first=True)
    output_lengths = model._get_feat_extract_output_lengths(
        torch.tensor(lengths, device=features.device)).long()
    mask = torch.arange(features.shape[1], device=features.device)[None, :] < output_lengths[:, None]
    hidden = model.feature_projection(features)
    hidden = model._mask_hidden_states(hidden, attention_mask=mask)
    return model.encoder(hidden, attention_mask=mask, return_dict=True).last_hidden_state
