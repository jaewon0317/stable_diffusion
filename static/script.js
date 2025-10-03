class PhotoStyleConverter {
    constructor() {
        this.capturedImage = null;
        this.transformedImage = null;
        this.selectedStyle = null;
        this.initializeApp();
    }

    async initializeApp() {
        this.setupEventListeners();
    }

    

    setupEventListeners() {
        const uploadContainer = document.getElementById('original-image-container');
        const imageUploadInput = document.getElementById('imageUpload');

        // Click to upload
        uploadContainer.addEventListener('click', () => imageUploadInput.click());
        imageUploadInput.addEventListener('change', (e) => this.handleImageUpload(e));

        // Drag and drop listeners
        uploadContainer.addEventListener('dragover', (e) => {
            e.preventDefault();
            e.stopPropagation();
            uploadContainer.style.borderColor = 'var(--primary-color)';
        });

        uploadContainer.addEventListener('dragleave', (e) => {
            e.preventDefault();
            e.stopPropagation();
            uploadContainer.style.borderColor = '#dee2e6'; // Original border color
        });

        uploadContainer.addEventListener('drop', (e) => {
            e.preventDefault();
            e.stopPropagation();
            uploadContainer.style.borderColor = '#dee2e6';
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                imageUploadInput.files = files;
                this.handleImageUpload({ target: imageUploadInput });
            }
        });

        document.querySelectorAll('.style-option').forEach(option => {
            option.addEventListener('click', (e) => this.selectStyle(e));
        });
        document.getElementById('transformImage').addEventListener('click', () => this.transformImage());
        document.getElementById('downloadOriginal').addEventListener('click', () => this.downloadImage('original'));
        document.getElementById('downloadTransformed').addEventListener('click', () => this.downloadImage('transformed'));
        
    }

    handleImageUpload(event) {
        const file = event.target.files[0];
        if (!file) return;

        const reader = new FileReader();
        reader.onload = (e) => {
            this.capturedImage = e.target.result;
            this.displayOriginalImage();
            this.enableTransformation();
            this.showNotification('이미지를 성공적으로 불러왔습니다!', 'success');
        };
        reader.readAsDataURL(file);
    }

    displayOriginalImage() {
        const container = document.getElementById('original-image-container');
        container.innerHTML = `<img src="${this.capturedImage}" alt="원본 이미지" style="width: 100%; height: 100%; object-fit: cover;">`;
    }

    selectStyle(event) {
        document.querySelectorAll('.style-option').forEach(option => {
            option.classList.remove('selected');
        });
        const target = event.currentTarget;
        target.classList.add('selected');
        this.selectedStyle = target.dataset.style;
        this.enableTransformation();
    }

    enableTransformation() {
        if (this.capturedImage && this.selectedStyle) {
            document.getElementById('transformImage').disabled = false;
        }
    }

    async transformImage() {
        if (!this.capturedImage || !this.selectedStyle) {
            this.showNotification('이미지를 선택하고 스타일을 선택해주세요.', 'error');
            return;
        }
        this.showLoading(true);
        try {
            const response = await fetch('http://localhost:5000/transform-image', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    imageData: this.capturedImage,
                    style: this.selectedStyle
                }),
            });
            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.error || '서버에서 오류가 발생했습니다.');
            }
            const data = await response.json();
            this.transformedImage = data.imageUrl;
            this.displayTransformedImage();
            this.enableDownloadAndEmail();
            this.showNotification(`${this.getStyleName(this.selectedStyle)} 스타일로 변환되었습니다!`, 'success');
        } catch (error) {
            console.error('이미지 변환 오류:', error);
            this.showNotification(`이미지 변환 중 오류: ${error.message}`, 'error');
        } finally {
            this.showLoading(false);
        }
    }

    displayTransformedImage() {
        const container = document.getElementById('transformed-image-container');
        container.innerHTML = `<img src="${this.transformedImage}" alt="변환된 이미지" style="width: 100%; height: 100%; object-fit: cover;">`;
    }

    

    downloadImage(type) {
        const imageData = type === 'original' ? this.capturedImage : this.transformedImage;
        const filename = type === 'original' ? 'original.jpg' : `${this.selectedStyle}-style.jpg`;
        if (!imageData) {
            this.showNotification('다운로드할 이미지가 없습니다.', 'error');
            return;
        }
        const link = document.createElement('a');
        link.download = filename;
        link.href = imageData;
        link.click();
    }

    

    getStyleName(style) {
        const styleNames = {
            'anime': '애니메이션', 'oil-painting': '유화', 'sketch': '스케치',
            'cyberpunk': '사이버펑크', 'watercolor': '수채화'
        };
        return styleNames[style] || style;
    }

    showLoading(show) {
        const transformedContainer = document.getElementById('transformed-image-container');

        if (show) {
            // Clear previous results
            transformedContainer.innerHTML = '';

            // Create and show the spinner dynamically
            const spinner = document.createElement('div');
            spinner.className = 'loading-spinner'; // Use class instead of ID
            spinner.style.display = 'block';
            spinner.innerHTML = `
                <div class="spinner-border" role="status">
                    <span class="visually-hidden">변환 중...</span>
                </div>
                <p class="mt-2">AI가 이미지를 변환하고 있습니다...</p>
            `;
            transformedContainer.appendChild(spinner);
        } else {
            // If an error occurs, hide the spinner.
            // If successful, displayTransformedImage will overwrite this anyway.
            const spinner = transformedContainer.querySelector('.loading-spinner');
            if (spinner) {
                spinner.style.display = 'none';
            }
        }
    }

    showNotification(message, type) {
        // Using the original bootstrap-based toast notification system
        const toastId = 'toast-' + Date.now();
        const toast = document.createElement('div');
        toast.id = toastId;
        // Basic styling to make it visible without bootstrap css if missing
        toast.style.position = 'fixed';
        toast.style.top = '20px';
        toast.style.right = '20px';
        toast.style.padding = '15px';
        toast.style.borderRadius = '5px';
        toast.style.color = 'white';
        toast.style.zIndex = '1050';
        let backgroundColor = '#007bff'; // default info
        if (type === 'success') backgroundColor = '#28a745';
        if (type === 'error') backgroundColor = '#dc3545';
        toast.style.backgroundColor = backgroundColor;

        toast.innerHTML = message;
        document.body.appendChild(toast);

        setTimeout(() => {
            document.body.removeChild(toast);
        }, 3000);
    }

    
}

document.addEventListener('DOMContentLoaded', () => {
    new PhotoStyleConverter();
});