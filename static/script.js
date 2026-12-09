
async function translateText() {

    const sentence = document.getElementById("sentence").value.trim();
    const result = document.getElementById("result");
    const heatmap = document.getElementById("heatmap");

    if (!sentence) {
        result.innerText = "Please enter an English sentence.";
        return;
    }

    result.innerText = "Translating...";
    heatmap.innerHTML = "Generating attention heatmap...";

    try {

        const response = await fetch("/translate", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ sentence: sentence })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Translation failed");
        }

        result.innerHTML =
            "<strong>French Translation:</strong><br>" +
            data.translation;

        const source = data.source_tokens;
        const target = data.translation.split(" ");
        const attention = data.attention;

        let table = '<table class="heatmap-table"><tr><th>French / English</th>';

        source.forEach(word => {
            table += `<th>${escapeHTML(word)}</th>`;
        });

        table += "</tr>";

        target.forEach((word, i) => {

            table += `<tr><th>${escapeHTML(word)}</th>`;

            source.forEach((sourceWord, j) => {

                const value = attention[i]?.[j] || 0;

                const intensity = Math.round(value * 255);

                table += `
                    <td style="background-color:rgba(99,85,199,${Math.min(value * 4, 1)})"
                        title="Attention: ${value.toFixed(3)}">
                        ${value.toFixed(2)}
                    </td>
                `;
            });

            table += "</tr>";
        });

        table += "</table>";

        heatmap.innerHTML = table;

    } catch (error) {

        result.innerText = "Error: " + error.message;
        heatmap.innerText = "Could not generate heatmap.";
    }
}

function escapeHTML(text) {
    return String(text).replace(/[&<>"']/g, char => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;"
    })[char]);
}
