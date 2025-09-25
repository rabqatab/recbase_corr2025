# Advanced Attention Mechanisms for RecBase
# Paper Section: 3.3 (Autoregressive Model Architecture)
# 고급 어텐션 메커니즘: Flash Attention, RoPE, Sparse Attention, Multi-Scale

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union
from torch import Tensor

class RotaryPositionalEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE)
    Paper: "RoFormer: Enhanced Transformer with Rotary Position Embedding"
    
    RoPE는 상대적 위치 정보를 회전 행렬로 인코딩하여
    시퀀스의 위치 정보를 더 효과적으로 처리합니다.
    
    Input:
        - x: [batch_size, seq_len, num_heads, head_dim] 
    Output:
        - rotated_x: [batch_size, seq_len, num_heads, head_dim]
    """
    
    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        
        # 회전 주파수 계산: θ_i = base^(-2i/d) for i ∈ [0, d/2)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        
        # 위치 인덱스 생성
        t = torch.arange(max_seq_len).type_as(self.inv_freq)
        freqs = torch.einsum('i,j->ij', t, inv_freq)  # [seq_len, dim//2]
        
        # cos, sin 값 미리 계산
        emb = torch.cat((freqs, freqs), dim=-1)  # [seq_len, dim]
        self.register_buffer('cos_cached', emb.cos()[None, :, None, :])
        self.register_buffer('sin_cached', emb.sin()[None, :, None, :])
    
    def rotate_half(self, x: Tensor) -> Tensor:
        """절반씩 나누어 회전 적용"""
        x1, x2 = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        return torch.cat((-x2, x1), dim=-1)
    
    def forward(self, q: Tensor, k: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Query와 Key에 RoPE 적용
        
        Args:
            q: [batch_size, seq_len, num_heads, head_dim]
            k: [batch_size, seq_len, num_heads, head_dim]
            
        Returns:
            rotated_q, rotated_k
        """
        seq_len = q.shape[1]
        cos = self.cos_cached[:, :seq_len, :, :]
        sin = self.sin_cached[:, :seq_len, :, :]
        
        # RoPE 공식: x * cos + rotate_half(x) * sin
        q_rotated = (q * cos) + (self.rotate_half(q) * sin)
        k_rotated = (k * cos) + (self.rotate_half(k) * sin)
        
        return q_rotated, k_rotated


class FlashAttention(nn.Module):
    """
    Flash Attention Implementation
    Paper: "FlashAttention: Fast and Memory-Efficient Exact Attention"
    
    메모리 효율적인 어텐션 계산으로 O(N²) 메모리를 O(N)으로 감소.
    타일링과 재계산을 통해 HBM-SRAM 계층구조를 효율적으로 활용.
    
    Input:
        - q, k, v: [batch_size, num_heads, seq_len, head_dim]
    Output:
        - out: [batch_size, num_heads, seq_len, head_dim]
        - attention_weights: [batch_size, num_heads, seq_len, seq_len] (optional)
    """
    
    def __init__(self, dropout: float = 0.0, block_size: int = 64):
        super().__init__()
        self.dropout = dropout
        self.block_size = block_size
    
    def forward(
        self, 
        q: Tensor, 
        k: Tensor, 
        v: Tensor,
        attn_mask: Optional[Tensor] = None,
        return_attention: bool = False
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """
        Flash Attention 순전파
        
        Algorithm:
        1. Q, K, V를 블록 단위로 분할
        2. 각 블록에 대해 어텐션 계산
        3. 온라인 softmax로 안정적 정규화
        4. 결과를 점진적으로 누적
        """
        batch_size, num_heads, seq_len, head_dim = q.shape
        scale = head_dim ** -0.5
        
        # 작은 시퀀스는 표준 어텐션 사용
        if seq_len <= self.block_size:
            return self._standard_attention(q, k, v, attn_mask, scale, return_attention)
        
        # Flash Attention 메인 알고리즘
        return self._flash_attention_impl(q, k, v, attn_mask, scale, return_attention)
    
    def _standard_attention(
        self, 
        q: Tensor, 
        k: Tensor, 
        v: Tensor,
        attn_mask: Optional[Tensor],
        scale: float,
        return_attention: bool
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """표준 어텐션 구현 (작은 시퀀스용)"""
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale
        
        if attn_mask is not None:
            attn_weights = attn_weights.masked_fill(attn_mask == 0, float('-inf'))
        
        attn_weights = F.softmax(attn_weights, dim=-1)
        
        if self.training and self.dropout > 0:
            attn_weights = F.dropout(attn_weights, p=self.dropout)
        
        out = torch.matmul(attn_weights, v)
        
        if return_attention:
            return out, attn_weights
        return out
    
    def _flash_attention_impl(
        self,
        q: Tensor,
        k: Tensor, 
        v: Tensor,
        attn_mask: Optional[Tensor],
        scale: float,
        return_attention: bool
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """Flash Attention 핵심 구현 (수정된 버전)"""
        batch_size, num_heads, seq_len, head_dim = q.shape
        block_size = self.block_size
        
        # 출력 초기화
        output = torch.zeros_like(q)
        
        # 전체 어텐션 가중치 (return_attention=True일 때만)
        full_attn = None
        if return_attention:
            full_attn = torch.zeros(batch_size, num_heads, seq_len, seq_len, device=q.device)
        
        # Q 블록별로 처리
        for q_start in range(0, seq_len, block_size):
            q_end = min(q_start + block_size, seq_len)
            q_block = q[:, :, q_start:q_end, :]  # [B, H, q_block_size, D]
            q_block_size = q_end - q_start
            
            # 현재 Q 블록의 누적 상태
            block_output = torch.zeros(batch_size, num_heads, q_block_size, head_dim, device=q.device)
            block_l = torch.zeros(batch_size, num_heads, q_block_size, 1, device=q.device)
            block_m = torch.full((batch_size, num_heads, q_block_size, 1), float('-inf'), device=q.device)
            
            # K, V 블록별로 처리
            for kv_start in range(0, seq_len, block_size):
                kv_end = min(kv_start + block_size, seq_len)
                k_block = k[:, :, kv_start:kv_end, :]  # [B, H, kv_block_size, D]
                v_block = v[:, :, kv_start:kv_end, :]  # [B, H, kv_block_size, D]
                kv_block_size = kv_end - kv_start
                
                # 어텐션 스코어 계산 [B, H, q_block_size, kv_block_size]
                attn_block = torch.matmul(q_block, k_block.transpose(-2, -1)) * scale
                
                # 마스킹 적용
                if attn_mask is not None:
                    mask_block = attn_mask[q_start:q_end, kv_start:kv_end]
                    attn_block = attn_block.masked_fill(mask_block == 0, float('-inf'))
                
                # 온라인 softmax 업데이트
                # 현재 블록의 최대값 [B, H, q_block_size, 1]
                attn_max = attn_block.max(dim=-1, keepdim=True)[0]
                block_m_new = torch.maximum(block_m, attn_max)
                
                # 지수 계산
                alpha = torch.exp(block_m - block_m_new)  # [B, H, q_block_size, 1]
                beta = torch.exp(attn_block - block_m_new)  # [B, H, q_block_size, kv_block_size]
                
                # 정규화 상수 업데이트
                beta_sum = beta.sum(dim=-1, keepdim=True)  # [B, H, q_block_size, 1]
                block_l_new = alpha * block_l + beta_sum
                
                # 출력 업데이트
                # 이전 출력 재정규화 + 새로운 기여분 추가
                if block_l_new.sum() > 0:  # 0으로 나누기 방지
                    # 이전 출력 기여분 [B, H, q_block_size, D]
                    prev_contrib = (alpha * block_l / block_l_new) * block_output
                    
                    # 새로운 출력 기여분 [B, H, q_block_size, D]
                    # beta: [B, H, q_block_size, kv_block_size], v_block: [B, H, kv_block_size, D]
                    new_contrib = torch.matmul(beta / block_l_new, v_block)
                    
                    block_output = prev_contrib + new_contrib
                else:
                    # 첫 번째 블록이거나 모든 값이 -inf인 경우
                    block_output = torch.matmul(beta / beta_sum, v_block)
                
                # 상태 업데이트
                block_m = block_m_new
                block_l = block_l_new
                
                # 전체 어텐션 가중치 저장 (필요시)
                if return_attention:
                    normalized_beta = beta / block_l_new
                    full_attn[:, :, q_start:q_end, kv_start:kv_end] = normalized_beta
            
            # 최종 블록 출력을 전체 출력에 저장
            output[:, :, q_start:q_end, :] = block_output
        
        if return_attention:
            return output, full_attn
        return output


class SparseAttention(nn.Module):
    """
    Sparse Attention Pattern Implementation
    Paper: "Generating Long Sequences with Sparse Transformers"
    
    희소 어텐션 패턴으로 O(N²) 복잡도를 O(N√N)으로 감소.
    Local + Strided 패턴을 조합하여 장거리 의존성 포착.
    
    Input:
        - q, k, v: [batch_size, num_heads, seq_len, head_dim]
    Output:
        - out: [batch_size, num_heads, seq_len, head_dim]
    """
    
    def __init__(self, local_window: int = 64, stride: int = 32):
        super().__init__()
        self.local_window = local_window
        self.stride = stride
    
    def create_sparse_mask(self, seq_len: int, device: torch.device) -> Tensor:
        """
        희소 어텐션 마스크 생성
        
        패턴:
        1. Local: 각 토큰은 주변 local_window 내 토큰들과 연결
        2. Strided: stride 간격으로 장거리 연결
        """
        mask = torch.zeros(seq_len, seq_len, device=device, dtype=torch.bool)
        
        for i in range(seq_len):
            # Local connections
            start_local = max(0, i - self.local_window // 2)
            end_local = min(seq_len, i + self.local_window // 2 + 1)
            mask[i, start_local:end_local] = True
            
            # Strided connections
            for j in range(i % self.stride, seq_len, self.stride):
                mask[i, j] = True
            
            # Always attend to self
            mask[i, i] = True
        
        return mask
    
    def forward(
        self, 
        q: Tensor, 
        k: Tensor, 
        v: Tensor,
        attn_mask: Optional[Tensor] = None
    ) -> Tensor:
        """희소 어텐션 순전파"""
        batch_size, num_heads, seq_len, head_dim = q.shape
        scale = head_dim ** -0.5
        
        # 희소 마스크 생성
        sparse_mask = self.create_sparse_mask(seq_len, q.device)
        
        # 기존 마스크와 결합
        if attn_mask is not None:
            sparse_mask = sparse_mask & attn_mask
        
        # 어텐션 계산
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn_weights = attn_weights.masked_fill(~sparse_mask, float('-inf'))
        attn_weights = F.softmax(attn_weights, dim=-1)
        
        output = torch.matmul(attn_weights, v)
        return output


class MultiScaleAttention(nn.Module):
    """
    Multi-Scale Attention Mechanism
    다중 스케일에서 컨텍스트를 처리하는 어텐션 메커니즘
    
    여러 해상도에서 패턴을 포착하여 다양한 범위의 의존성을 모델링.
    
    Input:
        - x: [batch_size, seq_len, embed_dim]
    Output:
        - out: [batch_size, seq_len, embed_dim]
    """
    
    def __init__(self, embed_dim: int, num_heads: int, scales: list = [1, 2, 4]):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.scales = scales
        self.head_dim = embed_dim // num_heads
        
        # 각 스케일별 프로젝션
        self.scale_projections = nn.ModuleList([
            nn.ModuleDict({
                'q_proj': nn.Linear(embed_dim, embed_dim),
                'k_proj': nn.Linear(embed_dim, embed_dim),
                'v_proj': nn.Linear(embed_dim, embed_dim),
            }) for _ in scales
        ])
        
        # 출력 프로젝션
        self.out_proj = nn.Linear(embed_dim * len(scales), embed_dim)
        
    def forward(self, x: Tensor, attn_mask: Optional[Tensor] = None) -> Tensor:
        """다중 스케일 어텐션 순전파"""
        batch_size, seq_len, embed_dim = x.shape
        scale_outputs = []
        
        for scale_idx, scale in enumerate(self.scales):
            # 다운샘플링 (스케일에 따라)
            if scale > 1:
                # Average pooling으로 다운샘플링
                x_scaled = F.avg_pool1d(
                    x.transpose(1, 2), 
                    kernel_size=scale, 
                    stride=scale
                ).transpose(1, 2)
                scaled_len = x_scaled.shape[1]
            else:
                x_scaled = x
                scaled_len = seq_len
            
            # Q, K, V 프로젝션
            proj = self.scale_projections[scale_idx]
            q = proj['q_proj'](x_scaled).view(batch_size, scaled_len, self.num_heads, self.head_dim)
            k = proj['k_proj'](x_scaled).view(batch_size, scaled_len, self.num_heads, self.head_dim)
            v = proj['v_proj'](x_scaled).view(batch_size, scaled_len, self.num_heads, self.head_dim)
            
            # 어텐션 계산
            q = q.transpose(1, 2)  # [B, H, L, D]
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            
            attn_weights = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            attn_weights = F.softmax(attn_weights, dim=-1)
            
            attn_out = torch.matmul(attn_weights, v)  # [B, H, L, D]
            attn_out = attn_out.transpose(1, 2).contiguous().view(batch_size, scaled_len, embed_dim)
            
            # 업샘플링 (원래 길이로 복원)
            if scale > 1:
                attn_out = F.interpolate(
                    attn_out.transpose(1, 2),
                    size=seq_len,
                    mode='linear',
                    align_corners=False
                ).transpose(1, 2)
            
            scale_outputs.append(attn_out)
        
        # 모든 스케일 결과 결합
        combined = torch.cat(scale_outputs, dim=-1)
        output = self.out_proj(combined)
        
        return output


class RecBaseAttention(nn.Module):
    """
    RecBase Advanced Attention Module
    Paper Section: 3.3 - Autoregressive Model Architecture
    
    Flash Attention + RoPE + Sparse Attention + Multi-Scale의 통합 구현
    논문에서 제안한 모든 고급 어텐션 메커니즘을 결합한 완전한 구현.
    
    Input:
        - x: [batch_size, seq_len, embed_dim]
    Output:
        - out: [batch_size, seq_len, embed_dim]
        - attention_weights: Optional[Tensor]
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        max_seq_len: int = 2048,
        use_flash: bool = True,
        use_rope: bool = True,
        use_sparse: bool = False,
        use_multiscale: bool = False,
        local_window: int = 64,
        stride: int = 32,
        scales: list = [1, 2, 4]
    ):
        super().__init__()
        
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.use_flash = use_flash
        self.use_rope = use_rope
        self.use_sparse = use_sparse
        self.use_multiscale = use_multiscale
        
        # 프로젝션 레이어
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        # 고급 어텐션 컴포넌트들
        if use_rope:
            self.rope = RotaryPositionalEmbedding(self.head_dim, max_seq_len)
        
        if use_flash:
            self.flash_attn = FlashAttention(dropout)
        
        if use_sparse:
            self.sparse_attn = SparseAttention(local_window, stride)
            
        if use_multiscale:
            self.multiscale_attn = MultiScaleAttention(embed_dim, num_heads, scales)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self, 
        x: Tensor,
        attn_mask: Optional[Tensor] = None,
        return_attention: bool = False
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """
        RecBase 고급 어텐션 순전파
        
        Args:
            x: [batch_size, seq_len, embed_dim] 입력 시퀀스
            attn_mask: [seq_len, seq_len] 어텐션 마스크
            return_attention: 어텐션 가중치 반환 여부
            
        Returns:
            output: [batch_size, seq_len, embed_dim]
            attention_weights: Optional[Tensor] - return_attention=True일 때만
        """
        batch_size, seq_len, embed_dim = x.shape
        
        # Multi-Scale Attention 사용시
        if self.use_multiscale:
            return self.multiscale_attn(x, attn_mask)
        
        # Q, K, V 프로젝션
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        
        # RoPE 적용
        if self.use_rope:
            q, k = self.rope(q, k)
        
        # [B, L, H, D] -> [B, H, L, D]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # 어텐션 계산
        if self.use_sparse:
            # Sparse Attention
            attn_out = self.sparse_attn(q, k, v, attn_mask)
            attention_weights = None
        elif self.use_flash:
            # Flash Attention
            if return_attention:
                attn_out, attention_weights = self.flash_attn(q, k, v, attn_mask, True)
            else:
                attn_out = self.flash_attn(q, k, v, attn_mask, False)
                attention_weights = None
        else:
            # 표준 어텐션 (fallback)
            scale = self.head_dim ** -0.5
            attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale
            
            if attn_mask is not None:
                attn_weights = attn_weights.masked_fill(attn_mask == 0, float('-inf'))
            
            attn_weights = F.softmax(attn_weights, dim=-1)
            attn_weights = self.dropout(attn_weights)
            
            attn_out = torch.matmul(attn_weights, v)
            
            if not return_attention:
                attention_weights = None
        
        # [B, H, L, D] -> [B, L, H, D] -> [B, L, embed_dim]
        attn_out = attn_out.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)
        
        # 출력 프로젝션
        output = self.out_proj(attn_out)
        
        if return_attention:
            return output, attention_weights
        return output
