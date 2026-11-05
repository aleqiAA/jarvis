const { Client, LocalAuth } = require('whatsapp-web.js');
const qrcode = require('qrcode-terminal');

const whatsapp = new Client({
    authStrategy: new LocalAuth(),
    puppeteer: {
        // FORCED ROUTE: Bypasses the .cache directory blocks by launching your normal computer browser directly
        executablePath: 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe', 
        args: [
            '--no-sandbox', 
            '--disable-setuid-sandbox',
            '--disable-dev-shm-usage',
            '--disable-extensions',
            '--disable-gpu',
            '--no-zygote',
            '--single-process'
        ],
        headless: true
    }
});

whatsapp.on('qr', (qr) => {
    console.log('\n======================================================');
    console.log('--- SCAN THIS QR CODE WITH WHATSAPP LINKED DEVICES ---');
    console.log('======================================================\n');
    qrcode.generate(qr, { small: true });
});

whatsapp.on('ready', () => {
    console.log('\n======================================================');
    console.log('APEX SYSTEM STATUS: ONLINE AND LISTENING FOR COMMANDS');
    console.log('======================================================\n');
});

whatsapp.on('message', async (msg) => {
    if (msg.body && msg.body.toLowerCase().startsWith('apex')) {
        const userPrompt = msg.body.replace(/apex/i, '').trim();
        console.log(`[Command Received]: ${userPrompt}`);
        
        try {
            const response = await fetch('http://localhost:11434/api/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    model: 'qwen2.5-coder:1.5b', 
                    messages: [
                        { 
                            role: 'system', 
                            content: 'You are Apex, a hyper-focused data engineering and automation assistant. Give highly precise, direct, and well-structured responses.' 
                        },
                        { role: 'user', content: userPrompt }
                    ],
                    stream: false
                })
            });
            
            const data = await response.json();
            msg.reply(data.message.content);
            console.log(`[Status]: Response dispatched successfully.`);
        } catch (error) {
            console.error('[Error Details]:', error.message);
            msg.reply("System Alert: Unable to communicate with the local Apex core engine. Please ensure Ollama is active.");
        }
    }
});

whatsapp.on('disconnected', () => {
    console.log('\n[Alert]: Apex has disconnected from the WhatsApp gateway.');
});

whatsapp.initialize();
