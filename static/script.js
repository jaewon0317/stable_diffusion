// === 빠른 방법: 서버 베이스 URL 하드코딩 ===
const API_BASE = "http://192.168.137.1:5000";

class PhotoStyleConverter {
  constructor() {
    // 상태
    this.capturedImage = null;     // base64 dataURL
    this.selectedStyle = null;     // 'sketch' | 'pixel'

    this.candidates = [];          // 생성된 base64 이미지들
    this.seeds = [];               // 각 이미지 seed
    this.selected = new Set();     // 멀티 선택 인덱스

    // DOM
    this.cacheEls();
    this.bindEvents();
  }

  // ---------- DOM 캐시 ----------
  cacheEls() {
    // 좌측
    this.uploadZone  = document.getElementById('original-image-container');
    this.uploadInput = document.getElementById('imageUpload');
    this.btnReupload = document.getElementById('btn-reupload');

    this.styleOptions = document.getElementById('styleOptions');
    this.btnGenerate  = document.getElementById('btn-generate');

    // 우측
    this.seedInfo   = document.getElementById('seedInfo');
    this.candLoading= document.getElementById('candLoading');
    this.grid       = document.getElementById('candidateGrid');
    this.actionBar  = document.getElementById('actionBar');
    this.btnRegen   = document.getElementById('btn-regenerate');
    this.btnEmail   = document.getElementById('btn-email');

    // QR 모달
    this.qrModal   = document.getElementById('qrModal');
    this.qrClose   = document.getElementById('qrClose');
    this.qrLoading = document.getElementById('qrLoading');
    this.qrResult  = document.getElementById('qrResult');
    this.qrImage   = document.getElementById('qrImage');
    this.qrLink    = document.getElementById('qrLink');
  }

  // ---------- 이벤트 ----------
  bindEvents() {
    // 업로드
    this.uploadZone.addEventListener('click', () => this.uploadInput.click());
    this.btnReupload.addEventListener('click', () => this.uploadInput.click());
    this.uploadInput.addEventListener('change', (e) => this.handleUpload(e.target.files?.[0]));

    // 드래그&드롭
    ['dragenter','dragover'].forEach(evt =>
      this.uploadZone.addEventListener(evt, e => { e.preventDefault(); this.uploadZone.classList.add('drag'); })
    );
    ['dragleave','drop'].forEach(evt =>
      this.uploadZone.addEventListener(evt, e => { e.preventDefault(); this.uploadZone.classList.remove('drag'); })
    );
    this.uploadZone.addEventListener('drop', (e) => {
      const file = e.dataTransfer.files?.[0];
      if (file) this.handleUpload(file);
    });

    // 스타일 선택
    this.styleOptions.querySelectorAll('.style-chip').forEach(btn => {
      btn.addEventListener('click', () => {
        this.styleOptions.querySelectorAll('.style-chip').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        this.selectedStyle = btn.dataset.style;
        this.updateGenerateEnabled();
      });
    });

    // 생성/다시 생성
    this.btnGenerate.addEventListener('click', () => this.requestCandidates());
    this.btnRegen.addEventListener('click',    () => this.requestCandidates());

    // QR (선택 전송)
    this.btnEmail.addEventListener('click', () => this.openQrModal());

    // 모달 닫기
    this.qrClose.addEventListener('click', () => this.closeQrModal());
    this.qrModal.addEventListener('click', (e) => {
      if (e.target === this.qrModal) this.closeQrModal();
    });
  }

  // ---------- 업로드 처리 ----------
  handleUpload(file) {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (e) => {
      this.capturedImage = e.target.result;
      this.uploadZone.innerHTML = `<img src="${this.capturedImage}" alt="원본" />`;
      this.updateGenerateEnabled();
    };
    reader.readAsDataURL(file);
  }

  updateGenerateEnabled() {
    this.btnGenerate.disabled = !(this.capturedImage && this.selectedStyle);
  }

  // ---------- 로딩 뷰 ----------
  setGridLoading(loading) {
    if (loading) {
      this.candLoading.classList.remove('hidden');
      this.grid.innerHTML = '';
      this.actionBar.style.display = 'none';
    } else {
      this.candLoading.classList.add('hidden');
    }
  }

  // ---------- 후보 요청 ----------
  async requestCandidates() {
    if (!this.capturedImage || !this.selectedStyle) return;

    // 초기화
    this.selected.clear();
    this.candidates = [];
    this.seeds = [];
    this.seedInfo.textContent = '';
    this.btnEmail.disabled = true;

    this.setGridLoading(true);

    try {
      const url = `${API_BASE}/transform-image`;

      const resp = await fetch(url, {
        method: 'POST',
        cache: 'no-store',
        headers: { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' },
        body: JSON.stringify({
          imageData: this.capturedImage,
          style: this.selectedStyle,
          num: 4
        })
      });

      if (!resp.ok) {
        let msg = '서버 오류';
        try { msg = (await resp.json()).error || msg; } catch {}
        throw new Error(msg);
      }

      const data = await resp.json();

      if (data.images && Array.isArray(data.images)) {
        this.candidates = data.images;
        this.seeds = data.seeds || [];
        const base = data.seed_base ?? null;
        this.seedInfo.textContent = base ? `seed base: ${base}` : '';
      } else if (data.imageUrl) {
        // 단일 응답일 때 임시로 4칸 채우기
        this.candidates = [data.imageUrl, data.imageUrl, data.imageUrl, data.imageUrl];
        this.seeds = [];
        this.seedInfo.textContent = '';
      }

      this.renderGrid();
      this.actionBar.style.display = this.candidates.length ? 'flex' : 'none';
    } catch (err) {
      console.error(err);
      alert(`생성 실패: ${err.message}`);
    } finally {
      this.setGridLoading(false);
    }
  }

  // ---------- 후보 그리드 렌더 ----------
  renderGrid() {
    if (!this.candidates.length) {
      this.grid.innerHTML = '';
      return;
    }

    this.grid.innerHTML = this.candidates.map((src, i) => `
      <figure class="tile" data-idx="${i}" title="클릭하여 선택 / 해제">
        <img src="${src}" alt="candidate-${i}">
        <span class="badge">#${i+1}${this.seeds[i]!==undefined ? ` · ${this.seeds[i]}` : ''}</span>
      </figure>
    `).join('');

    // 멀티 선택 토글
    this.grid.querySelectorAll('.tile').forEach(tile => {
      tile.addEventListener('click', () => {
        const idx = parseInt(tile.dataset.idx, 10);
        if (this.selected.has(idx)) {
          this.selected.delete(idx);
          tile.classList.remove('selected');
        } else {
          this.selected.add(idx);
          tile.classList.add('selected');
        }
        // 선택 있을 때만 QR 버튼 활성화
        this.btnEmail.disabled = this.selected.size === 0;
      });
    });
  }

  // ---------- QR 모달 ----------
  openQrModal() {
    if (!this.selected.size) {
      alert('선택된 이미지가 없습니다.');
      return;
    }
    // 초기 상태
    this.qrLoading.classList.remove('hidden');
    this.qrResult.classList.add('hidden');
    this.qrImage.src = '';
    this.qrLink.href = '#';

    this.qrModal.classList.remove('hidden');
    this.qrModal.setAttribute('aria-hidden', 'false');

    // 서버에 선택된 이미지를 보내 QR 생성 트리거
    this.buildQrBundle().catch(err => {
      alert(`QR 생성 실패: ${err.message}`);
      this.closeQrModal();
    });
  }

  closeQrModal() {
    this.qrModal.classList.add('hidden');
    this.qrModal.setAttribute('aria-hidden', 'true');
  }

  // ---------- 서버에 번들 생성 요청 ----------
  async buildQrBundle() {
    // 선택된 인덱스의 dataURL만 전송
    const images = [...this.selected].map(i => this.candidates[i]);

    const resp = await fetch(`${API_BASE}/make-download`, {
      method: 'POST',
      cache: 'no-store',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ images, style: this.selectedStyle })
    });

    if (!resp.ok) {
      let msg = '서버 오류';
      try { msg = (await resp.json()).error || msg; } catch {}
      throw new Error(msg);
    }

    const data = await resp.json();
    if (!data || !data.qr || !data.url) {
      throw new Error('QR 응답 형식이 올바르지 않습니다.');
    }

    // 로딩 → 결과
    this.qrLoading.classList.add('hidden');
    this.qrResult.classList.remove('hidden');

    this.qrImage.src = data.qr;  // data:image/png;base64,...
    this.qrLink.href = data.url; // http://192.168.137.1:5000/b/<token>
  }
}

document.addEventListener('DOMContentLoaded', () => new PhotoStyleConverter());
