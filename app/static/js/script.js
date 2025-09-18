document.addEventListener('DOMContentLoaded', function() {
    const uploadForm = document.getElementById('uploadForm');
    const submitBtn = document.getElementById('submitBtn');
    const loadingSection = document.getElementById('loadingSection');
    const resultsSection = document.getElementById('resultsSection');
    const originalImage = document.getElementById('originalImage');
    const processedImage = document.getElementById('processedImage');
    const diagnosisAlert = document.getElementById('diagnosisAlert');
    const diagnosisText = document.getElementById('diagnosisText');
    const detectedTypes = document.getElementById('detectedTypes');
    const probabilityTable = document.getElementById('probabilityTable');

    uploadForm.addEventListener('submit', async function(e) {
        e.preventDefault();
        
        // Show loading indicator
        submitBtn.disabled = true;
        loadingSection.classList.remove('d-none');
        resultsSection.classList.add('d-none');
        
        // Get form data
        const formData = new FormData(uploadForm);
        
        try {
            // Send request to API
            const response = await fetch('/upload/', {
                method: 'POST',
                body: formData
            });
            
            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.detail || 'Error processing the image');
            }
            
            const data = await response.json();
            displayResults(data);
        } catch (error) {
            alert('Error: ' + error.message);
            console.error('Error:', error);
        } finally {
            // Hide loading indicator
            submitBtn.disabled = false;
            loadingSection.classList.add('d-none');
        }
    });
    
    function displayResults(data) {
        // Display images
        originalImage.src = data.original_image;
        processedImage.src = data.processed_image;
        
        // Update diagnosis alert
        const hasHemorrhage = data.prediction.has_hemorrhage;
        if (hasHemorrhage) {
            diagnosisAlert.className = 'alert alert-hemorrhage';
            diagnosisText.textContent = 'HEMORRHAGE DETECTED';
        } else {
            diagnosisAlert.className = 'alert alert-normal';
            diagnosisText.textContent = 'NO HEMORRHAGE DETECTED';
        }
        
        // Update detected types
        if (hasHemorrhage) {
            const types = data.prediction.hemorrhage_types;
            detectedTypes.innerHTML = `<p class="mb-0"><strong>Detected types:</strong> ${types}</p>`;
        } else {
            detectedTypes.innerHTML = `<p class="mb-0">No hemorrhage detected.</p>`;
        }
        
        // Update probability table
        probabilityTable.innerHTML = '';
        const classProbs = data.prediction.class_probabilities;
        const classPreds = data.prediction.class_predictions;
        
        // Sort by probability in descending order
        const sortedClasses = Object.keys(classProbs).sort((a, b) => {
            return classProbs[b] - classProbs[a];
        });
        
        sortedClasses.forEach(className => {
            const probability = classProbs[className];
            const isPredicted = classPreds[className] === 1;
            
            const row = document.createElement('tr');
            
            // Add result highlighting
            if (isPredicted) {
                row.className = 'table-danger';
            }
            
            row.innerHTML = `
                <td>${className}</td>
                <td>${(probability * 100).toFixed(2)}%</td>
                <td>${isPredicted ? 'Positive' : 'Negative'}</td>
                
            `;
            
            probabilityTable.appendChild(row);
        });
        
        // Show results section
        resultsSection.classList.remove('d-none');
    }
});