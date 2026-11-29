import torch.nn.functional as F
from module import HeterGConv_Edge, HeterGConvLayer, SenShift_Feat
import torch.nn as nn
import torch
from utils import batch_to_all_tva


class GraphSmile(nn.Module):

    def __init__(self, args, embedding_dims, n_classes_emo):
        super(GraphSmile, self).__init__()
        self.textf_mode = args.textf_mode
        self.no_cuda = args.no_cuda
        self.win_p = args.win[0]
        self.win_f = args.win[1]
        self.modals = args.modals
        self.shift_win = args.shift_win

        if self.textf_mode == 'concat4' or self.textf_mode == 'sum4':
            self.used_t_indices = [0, 1, 2, 3]
        elif self.textf_mode == 'concat2' or self.textf_mode == 'sum2':
            self.used_t_indices = [0, 1]
        elif self.textf_mode == 'textf0':
            self.used_t_indices = [0]
        elif self.textf_mode == 'textf1':
            self.used_t_indices = [1]
        elif self.textf_mode == 'textf2':
            self.used_t_indices = [2]
        elif self.textf_mode == 'textf3':
            self.used_t_indices = [3]
        else:
            raise ValueError(f"unsupported: {self.textf_mode}")
        self.batchnorms_t = nn.ModuleList([
            nn.BatchNorm1d(embedding_dims[0]) for _ in self.used_t_indices])

        if self.textf_mode.startswith('concat'):
            in_dims_t = len(self.used_t_indices) * embedding_dims[0]
        else:
            in_dims_t = embedding_dims[0]
        self.dim_layer_t = nn.Sequential(nn.Linear(in_dims_t, args.hidden_dim),
                                         nn.LeakyReLU(), nn.Dropout(args.drop))
        self.dim_layer_v = nn.Sequential(
            nn.Linear(embedding_dims[1], args.hidden_dim),
            nn.LeakyReLU(),
            nn.Dropout(args.drop),
        )
        self.dim_layer_a = nn.Sequential(
            nn.Linear(embedding_dims[2], args.hidden_dim),
            nn.LeakyReLU(),
            nn.Dropout(args.drop),
        )

        hetergconvLayer_tv = HeterGConvLayer(args.hidden_dim, args.drop,
                                             args.no_cuda)
        self.hetergconv_tv = HeterGConv_Edge(
            args.hidden_dim,
            hetergconvLayer_tv,
            args.heter_n_layers[0],
            args.drop,
            args.no_cuda,
            use_res=not args.no_res,
            use_fc_res=not args.no_fcres,
        )
        hetergconvLayer_ta = HeterGConvLayer(args.hidden_dim, args.drop,
                                             args.no_cuda)
        self.hetergconv_ta = HeterGConv_Edge(
            args.hidden_dim,
            hetergconvLayer_ta,
            args.heter_n_layers[1],
            args.drop,
            args.no_cuda,
            use_res=not args.no_res,
            use_fc_res=not args.no_fcres,
        )
        hetergconvLayer_va = HeterGConvLayer(args.hidden_dim, args.drop,
                                             args.no_cuda)
        self.hetergconv_va = HeterGConv_Edge(
            args.hidden_dim,
            hetergconvLayer_va,
            args.heter_n_layers[2],
            args.drop,
            args.no_cuda,
            use_res=not args.no_res,
            use_fc_res=not args.no_fcres,
        )

        self.modal_fusion = nn.Sequential(
            nn.Linear(args.hidden_dim, args.hidden_dim),
            nn.LeakyReLU(),
        )

        self.emo_output = nn.Linear(args.hidden_dim, n_classes_emo)
        self.sen_output = nn.Linear(args.hidden_dim, 3)
        self.senshift = SenShift_Feat(args.hidden_dim, args.drop,
                                      args.shift_win)

        # p5 branch self-distillation. Built last and only when enabled, so the
        # RNG draws (and therefore the flags-off run) match the baseline exactly.
        self.branch_sd = getattr(args, 'branch_sd', 0.0)
        self.branch_mkl = getattr(args, 'branch_mkl', 0.0)
        self.sd_tau = getattr(args, 'sd_tau', 2.0)
        self.sd_loss = None
        if self.branch_sd > 0 or self.branch_mkl > 0:
            self.aux_heads = nn.ModuleList(
                [nn.Linear(args.hidden_dim, n_classes_emo) for _ in range(6)])

        # p6 depth self-distillation (KD idea B). Exit k reads the residual running
        # sum after k graph layers, fused exactly like H. Built last for RNG parity.
        self.depth_sd = getattr(args, 'depth_sd', 0.0)
        self.depth_ce = getattr(args, 'depth_ce', 0.0)
        self.depth_on = self.depth_sd > 0 or self.depth_ce > 0
        self.depth_scale = 1.0  # set per epoch by run.py --depth_ramp
        if self.depth_on:
            n_layers = args.heter_n_layers
            if len(set(n_layers)) != 1 or args.no_res:
                raise ValueError('--depth_sd/--depth_ce need equal heter_n_layers and residuals on')
            self.depth_exits = list(getattr(args, 'depth_exits', None) or range(1, n_layers[0]))
            if not all(1 <= k <= n_layers[0] for k in self.depth_exits):
                raise ValueError(f'--depth_exits must lie in 1..{n_layers[0]}')
            self.exit_heads = nn.ModuleList(
                [nn.Linear(args.hidden_dim, n_classes_emo) for _ in self.depth_exits])
            for conv in (self.hetergconv_tv, self.hetergconv_ta, self.hetergconv_va):
                conv.keep_partials = True

    def _fuse(self, tv, ta, va):
        # Same summation order as the original code, so H is bit-identical.
        mf = self.modal_fusion
        return (mf(tv[0]) + mf(ta[0]) + mf(tv[1]) + mf(va[0]) + mf(ta[1]) +
                mf(va[1])) / 6

    def forward(self, feature_t0, feature_t1, feature_t2, feature_t3,
                feature_v, feature_a, umask, qmask, dia_lengths):

        all_t_features = [feature_t0, feature_t1, feature_t2, feature_t3]
        seq_len_t, batch_size_t, feature_dim_t = feature_t0.shape
        used_t_features = []
        for idx, bn in zip(self.used_t_indices, self.batchnorms_t):
            feat = all_t_features[idx]
            feat_bn = bn(feat.transpose(0, 1).reshape(-1, feature_dim_t))
            feat_bn = feat_bn.reshape(batch_size_t, seq_len_t, feature_dim_t).transpose(1, 0)
            used_t_features.append(feat_bn)

        if self.textf_mode in ['concat4', 'concat2']:
            merged_t_feat = torch.cat(used_t_features, dim=-1)
        elif self.textf_mode in ['sum4', 'sum2']:
            merged_t_feat = sum(used_t_features) / len(used_t_features)
        else:
            merged_t_feat = used_t_features[0]
        featdim_t = self.dim_layer_t(merged_t_feat)
        featdim_v, featdim_a = self.dim_layer_v(feature_v), self.dim_layer_a(
            feature_a)

        emo_t, emo_v, emo_a = featdim_t, featdim_v, featdim_a

        emo_t, emo_v, emo_a = batch_to_all_tva(emo_t, emo_v, emo_a,
                                               dia_lengths, self.no_cuda)

        featheter_tv, heter_edge_index = self.hetergconv_tv(
            (emo_t, emo_v), dia_lengths, self.win_p, self.win_f)
        featheter_ta, heter_edge_index = self.hetergconv_ta(
            (emo_t, emo_a), dia_lengths, self.win_p, self.win_f,
            heter_edge_index)
        featheter_va, heter_edge_index = self.hetergconv_va(
            (emo_v, emo_a), dia_lengths, self.win_p, self.win_f,
            heter_edge_index)

        feat_fusion = self._fuse(featheter_tv, featheter_ta, featheter_va)

        logit_emo = self.emo_output(feat_fusion)

        self.sd_loss = None
        if self.training and (self.branch_sd > 0 or self.branch_mkl > 0):
            # streams in order: t<-v, v<-t, t<-a, a<-t, v<-a, a<-v (rows are real utterances only)
            streams = [featheter_tv[0], featheter_tv[1], featheter_ta[0],
                       featheter_ta[1], featheter_va[0], featheter_va[1]]
            aux = [h(self.modal_fusion(x)) for h, x in zip(self.aux_heads, streams)]
            loss = feat_fusion.new_zeros(())
            if self.branch_sd > 0:
                T = self.sd_tau
                p_t = F.softmax(logit_emo.detach() / T, -1)
                kd = sum(F.kl_div(F.log_softmax(z / T, -1), p_t, reduction='batchmean')
                         for z in aux) / len(aux)
                loss = loss + self.branch_sd * T * T * kd
            if self.branch_mkl > 0:
                br = [(aux[0] + aux[1]) / 2, (aux[2] + aux[3]) / 2, (aux[4] + aux[5]) / 2]
                lp = [F.log_softmax(z, -1) for z in br]
                mkl, n = 0.0, 0
                for i in range(3):
                    for j in range(3):
                        if i != j:
                            mkl = mkl + F.kl_div(lp[j], lp[i], log_target=True, reduction='batchmean')
                            n += 1
                loss = loss + self.branch_mkl * mkl / n
            self.sd_loss = loss

        extras = {}
        if self.depth_on:
            parts = (self.hetergconv_tv.partials, self.hetergconv_ta.partials,
                     self.hetergconv_va.partials)
            exit_logits = torch.stack([
                head(self._fuse(parts[0][k - 1], parts[1][k - 1], parts[2][k - 1]))
                for head, k in zip(self.exit_heads, self.depth_exits)])  # (K, N, C)
            extras['exit_logits'] = exit_logits
            if self.training and self.depth_sd > 0:
                T = self.sd_tau
                p_t = F.softmax(logit_emo.detach() / T, -1)
                kd = sum(F.kl_div(F.log_softmax(z / T, -1), p_t, reduction='batchmean')
                         for z in exit_logits) / len(exit_logits)
                d = self.depth_sd * self.depth_scale * T * T * kd
                self.sd_loss = d if self.sd_loss is None else self.sd_loss + d
        if self.sd_loss is not None:
            extras['sd_loss'] = self.sd_loss
        logit_sen = self.sen_output(feat_fusion)

        logit_shift = self.senshift(feat_fusion, feat_fusion, dia_lengths)

        if extras:
            # returned (not just stored) so DDP sees the aux/exit heads in the forward graph
            return logit_emo, logit_sen, logit_shift, feat_fusion, extras
        return logit_emo, logit_sen, logit_shift, feat_fusion
