document.getElementById('predictionForm').addEventListener('submit', async function(e) {
    e.preventDefault();

    const submitBtn = document.getElementById('submitBtn');
    submitBtn.innerText = "Processing...";
    submitBtn.disabled = true;

    const payload = {
        road_type: document.getElementById('road_type').value,
        num_lanes: parseInt(document.getElementById('num_lanes').value),
        curvature: parseFloat(document.getElementById('curvature').value),
        speed_limit: parseInt(document.getElementById('speed_limit').value),
        lighting: document.getElementById('lighting').value,
        weather: document.getElementById('weather').value,
        road_signs_present: document.getElementById('road_signs_present').checked,
        public_road: document.getElementById('public_road').checked,
        time_of_day: document.getElementById('time_of_day').value,
        holiday: document.getElementById('holiday').checked,
        school_season: document.getElementById('school_season').checked,
        num_reported_accidents: parseInt(document.getElementById('num_reported_accidents').value)
    };

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(payload)
        });

        const data = await response.json();

        if (data.success) {
            document.getElementById('finalScore').innerText = data.result.accident_risk;
            document.getElementById('resultCard').classList.remove('hidden');
        } else {
            alert("Error: " + data.error);
        }
    } catch (error) {
        alert("Could not connect to Flask Server!");
        console.error(error);
    } finally {
        submitBtn.innerText = "Predict Risk";
        submitBtn.disabled = false;
    }
});