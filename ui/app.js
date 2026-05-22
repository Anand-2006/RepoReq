console.log('app.js loaded');
document.addEventListener('DOMContentLoaded', () => {
    console.log('DOMContentLoaded fired');
    const analyzeBtn = document.getElementById('analyze-btn');
    const repoUrlInput = document.getElementById('repo-url');
    const dashboard = document.getElementById('dashboard');
    const loadingOverlay = document.getElementById('loading-overlay');
    
    // Chat elements
    const chatInput = document.getElementById('chat-input');
    const sendBtn = document.getElementById('send-btn');
    const chatHistory = document.getElementById('chat-history');

    analyzeBtn.addEventListener('click', async () => {
        console.log('Analyze button clicked');
        const url = repoUrlInput.value.trim();
        if (!url) {
            alert('Please enter a valid repository URL.');
            return;
        }

        // Show loading
        loadingOverlay.style.display = 'flex';
        dashboard.style.display = 'none';

        try {
            const response = await fetch('/api/analyze', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ url })
            });

            if (!response.ok) {
                const err = await response.json();
                throw new Error(err.error || 'Failed to analyze repository');
            }

            const data = await response.json();
            renderDashboard(data);
            
            dashboard.style.display = 'flex';
        } catch (error) {
            alert(error.message);
        } finally {
            loadingOverlay.style.display = 'none';
        }
    });

    function renderDashboard(data) {
        renderStats(data.stats);
        renderInsights(data.insights);
        renderGraph(data.graph);
    }

    function renderStats(stats) {
        const statsContainer = document.getElementById('stats-container');
        if (!stats) return;

        statsContainer.innerHTML = stats.map(stat => `
            <div class="stat-item">
                <div class="stat-label">${stat.label}</div>
                <div class="stat-value">${stat.value}</div>
            </div>
        `).join('');
    }

    function renderInsights(insights) {
        const insightsContainer = document.getElementById('insights-container');
        if (!insights) return;

        insightsContainer.innerHTML = insights.map(insight => `
            <div class="insight-item ${insight.type}">
                <div class="insight-title">${insight.title}</div>
                <div class="insight-desc">${insight.desc}</div>
                ${insight.code ? `<code class="insight-code">${insight.code}</code>` : ''}
                <div class="insight-desc" style="margin-top: 0.75rem;"><strong>Analysis:</strong> <br>${insight.fix.replace(/\\n/g, '<br>')}</div>
            </div>
        `).join('');
    }

    function renderGraph(graphData) {
        if (!graphData) return;

        const nodes = new vis.DataSet(graphData.nodes);
        const edges = new vis.DataSet(graphData.edges);

        const container = document.getElementById('network-graph');
        const data = { nodes, edges };
        
        const options = {
            nodes: {
                shape: 'dot',
                scaling: { min: 10, max: 35 },
                font: { size: 14, face: 'Inter, system-ui, sans-serif' },
                borderWidth: 2,
                shadow: true
            },
            edges: {
                color: '#cbd5e1',
                smooth: { type: 'continuous' },
                width: 2
            },
            physics: {
                barnesHut: {
                    gravitationalConstant: -2000,
                    centralGravity: 0.3,
                    springLength: 150,
                    springConstant: 0.04,
                    damping: 0.09,
                    avoidOverlap: 0.1
                }
            },
            interaction: {
                hover: true,
                tooltipDelay: 200
            }
        };
        new vis.Network(container, data, options);
    }

    // Chat functionality
    function addChatMessage(text, sender) {
        const msgDiv = document.createElement('div');
        msgDiv.className = `chat-message ${sender}`;
        msgDiv.textContent = text;
        chatHistory.appendChild(msgDiv);
        chatHistory.scrollTop = chatHistory.scrollHeight;
    }

    sendBtn.addEventListener('click', async () => {
        const text = chatInput.value.trim();
        if (!text) return;
        
        addChatMessage(text, 'user');
        chatInput.value = '';
        
        try {
            const url = repoUrlInput.value.trim();
            const response = await fetch('/api/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ message: text, url })
            });

            if (!response.ok) {
                throw new Error('Failed to send message');
            }

            const data = await response.json();
            addChatMessage(data.reply, 'bot');
        } catch (error) {
            addChatMessage("Error: " + error.message, 'bot');
        }
    });

    chatInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') {
            sendBtn.click();
        }
    });
});
