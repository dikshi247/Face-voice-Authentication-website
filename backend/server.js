// server.js
// Biometric Authentication Server (Option A: face samples stored as JSON array)
// Run: node server.js

const express = require('express');
const mysql = require('mysql2/promise');
const cors = require('cors');
const bcrypt = require('bcrypt');
const bodyParser = require('body-parser');

const app = express();
const PORT = 3000;

// Middleware
app.use(cors());
app.use(bodyParser.json({ limit: '100mb' }));
app.use(bodyParser.urlencoded({ limit: '100mb', extended: true }));
// Serve static frontend files from /public
const path = require('path');
app.use(express.static(path.join(__dirname, '..', 'frontend', 'public')));



// MySQL Connection Configuration - change credentials as needed
const dbConfig = {
    host: 'localhost',
    user: 'root',
    password: 'Sudeep@9380', // change if needed
    database: 'biometric_auth'
};

let pool = null;

/**
 * Initialize DB (create database, pool and tables) and return pool
 */
async function initializeDatabase() {
    try {
        // connect without database to ensure DB exists
        const tmpConn = await mysql.createConnection({
            host: dbConfig.host,
            user: dbConfig.user,
            password: dbConfig.password
        });

        await tmpConn.query(`CREATE DATABASE IF NOT EXISTS \`${dbConfig.database}\``);
        await tmpConn.end();

        // create pool with database
        pool = mysql.createPool({
            ...dbConfig,
            connectionLimit: 10,
            waitForConnections: true
        });

        // Create tables
        await pool.query(`
            CREATE TABLE IF NOT EXISTS users (
                id INT AUTO_INCREMENT PRIMARY KEY,
                username VARCHAR(255) UNIQUE NOT NULL,
                email VARCHAR(255) NOT NULL,
                password VARCHAR(255) NOT NULL,
                face_data LONGTEXT NULL,
                voice_data LONGTEXT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_login TIMESTAMP NULL
            )
        `);

        await pool.query(`
            CREATE TABLE IF NOT EXISTS login_history (
                id INT AUTO_INCREMENT PRIMARY KEY,
                user_id INT NULL,
                username VARCHAR(255),
                auth_type VARCHAR(50),
                success BOOLEAN,
                reason VARCHAR(255),
                attempt_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        `);

        console.log('✅ Database initialized successfully');
        return pool;
    } catch (err) {
        console.error('❌ Database initialization error:', err);
        throw err;
    }
}

/***********************
 * Helper utilities
 ***********************/
async function logLoginAttempt(userId, username, authType, success, reason) {
    try {
        await pool.query(
            'INSERT INTO login_history (user_id, username, auth_type, success, reason) VALUES (?, ?, ?, ?, ?)',
            [userId, username, authType, success ? 1 : 0, reason]
        );
    } catch (err) {
        console.error('Error logging login attempt:', err);
    }
}

/**
 * Simple demo similarity between two base64 image strings.
 * This is a naive string-prefix check — good enough for demo.
 * Returns similarity 0..1
 */
function compareFaceStrings(faceA, faceB) {
    if (!faceA || !faceB) return 0;
    try {
        // compare prefix length up to 500 characters (adjust for tolerance)
        const prefixLength = 300;
        const aSub = faceA.substring(0, prefixLength);
        const bSub = faceB.substring(0, prefixLength);
        return aSub === bSub ? 0.95 : 0.35;
    } catch (err) {
        return 0;
    }
}

/**
 * Compare incoming face image against an array of stored samples, return best similarity.
 */
function bestFaceSimilarity(incomingFace, storedSamples) {
    if (!incomingFace || !storedSamples || !Array.isArray(storedSamples) || storedSamples.length === 0) return 0;
    let best = 0;
    for (const sample of storedSamples) {
        const sim = compareFaceStrings(incomingFace, sample);
        if (sim > best) best = sim;
    }
    return best;
}

/**
 * Simple voice comparator for demo: returns true if prefixes match.
 * In production, use proper voice processing.
 */
function compareVoiceStrings(v1, v2) {
    if (!v1 || !v2) return false;
    try {
        const prefixLength = 120;
        return v1.substring(0, prefixLength) === v2.substring(0, prefixLength);
    } catch (err) {
        return false;
    }
}

/***********************
 * Routes
 ***********************/

// Health
app.get('/api/health', (req, res) => {
    res.json({ success: true, message: 'Server running' });
});

// Get all users - parse face_data JSON if present
app.get('/api/users', async (req, res) => {
    try {
        const [rows] = await pool.query('SELECT id, username, email, face_data, voice_data, created_at, last_login FROM users ORDER BY created_at DESC');
        // parse face_data JSON to array if possible
        const users = rows.map(r => {
            let parsedFace = null;
            try {
                if (r.face_data) parsedFace = JSON.parse(r.face_data);
            } catch (e) {
                // not JSON, fallback to string
                parsedFace = r.face_data || null;
            }
            return {
                id: r.id,
                username: r.username,
                email: r.email,
                face_data: parsedFace,  // either null, string, or array
                voice_data: r.voice_data || null,
                created_at: r.created_at,
                last_login: r.last_login
            };
        });
        res.json({ success: true, users });
    } catch (err) {
        console.error('Error fetching users:', err);
        res.json({ success: false, message: 'Failed to fetch users' });
    }
});

// Register new user
app.post('/api/register', async (req, res) => {
    try {
        // Accept either faceSamples (array) OR faceData (string) for backward compatibility
        const { username, email, password, faceSamples, faceData, voiceData } = req.body;

        if (!username || !email || !password) {
            return res.json({ success: false, message: 'username, email and password are required' });
        }

        // check duplicate username
        const [existing] = await pool.query('SELECT id FROM users WHERE username = ?', [username]);
        if (existing.length > 0) {
            return res.json({ success: false, message: 'Username already exists' });
        }

        // hash password
        const hashed = await bcrypt.hash(password, 10);

        // prepare face_data to store: prefer faceSamples (array)
        let face_data_to_store = null;
        if (faceSamples && Array.isArray(faceSamples) && faceSamples.length > 0) {
            // store as JSON string
            face_data_to_store = JSON.stringify(faceSamples);
        } else if (faceData) {
            // single sample provided
            face_data_to_store = JSON.stringify([faceData]);
        }

        // voiceData expected to be base64/dataURL string
        const voice_to_store = voiceData || null;

        const [result] = await pool.query(
            'INSERT INTO users (username, email, password, face_data, voice_data) VALUES (?, ?, ?, ?, ?)',
            [username, email, hashed, face_data_to_store, voice_to_store]
        );

        console.log(`✅ User registered: ${username} (ID: ${result.insertId})`);
        res.json({ success: true, userId: result.insertId, message: 'User registered successfully' });
    } catch (err) {
        console.error('Registration error:', err);
        res.json({ success: false, message: 'Registration failed: ' + err.message });
    }
});

// Password login
app.post('/api/login/password', async (req, res) => {
    try {
        const { username, password } = req.body;
        if (!username || !password) return res.json({ success: false, message: 'Username and password required' });

        const [rows] = await pool.query('SELECT * FROM users WHERE username = ?', [username]);
        if (rows.length === 0) {
            await logLoginAttempt(null, username, 'password', false, 'User not found');
            return res.json({ success: false, message: 'Invalid username or password' });
        }
        const user = rows[0];
        const ok = await bcrypt.compare(password, user.password);
        if (!ok) {
            await logLoginAttempt(user.id, username, 'password', false, 'Invalid password');
            return res.json({ success: false, message: 'Invalid username or password' });
        }

        // update last_login
        await pool.query('UPDATE users SET last_login = NOW() WHERE id = ?', [user.id]);
        await logLoginAttempt(user.id, username, 'password', true, 'Success');

        res.json({
            success: true,
            user: {
                id: user.id,
                username: user.username,
                email: user.email,
                lastLogin: user.last_login
            }
        });
    } catch (err) {
        console.error('Password login error:', err);
        res.json({ success: false, message: 'Login failed' });
    }
});

// Face login
// Expects: { username, faceData } where faceData is a base64/dataURL string
app.post('/api/login/face', async (req, res) => {
    try {
        const { username, faceData } = req.body;
        if (!username || !faceData) return res.json({ success: false, message: 'username and faceData required' });

        const [rows] = await pool.query('SELECT * FROM users WHERE username = ?', [username]);
        if (rows.length === 0) {
            await logLoginAttempt(null, username, 'face', false, 'User not found');
            return res.json({ success: false, message: 'User not found' });
        }
        const user = rows[0];

        if (!user.face_data) {
            await logLoginAttempt(user.id, username, 'face', false, 'No face data registered');
            return res.json({ success: false, message: 'No face data registered for this user' });
        }

        // parse stored face_data (JSON expected)
        let storedSamples = null;
        try {
            storedSamples = JSON.parse(user.face_data);
            if (!Array.isArray(storedSamples)) storedSamples = [storedSamples];
        } catch (e) {
            // fallback: treat as single string
            storedSamples = [user.face_data];
        }

        const bestSim = bestFaceSimilarity(faceData, storedSamples);
        const THRESHOLD = 0.75; // demo threshold, tune as required

        if (bestSim >= THRESHOLD) {
            await pool.query('UPDATE users SET last_login = NOW() WHERE id = ?', [user.id]);
            await logLoginAttempt(user.id, username, 'face', true, 'Success');

            console.log(`✅ Face login success for ${username} (similarity: ${bestSim.toFixed(3)})`);
            return res.json({
                success: true,
                user: {
                    id: user.id,
                    username: user.username,
                    email: user.email,
                    lastLogin: user.last_login
                }
            });
        } else {
            await logLoginAttempt(user.id, username, 'face', false, 'Face not matched');
            return res.json({ success: false, message: 'Face authentication failed' });
        }
    } catch (err) {
        console.error('Face login error:', err);
        res.json({ success: false, message: 'Face authentication failed' });
    }
});

// Voice login
// Expects: { username, voiceData } where voiceData is base64/dataURL string
app.post('/api/login/voice', async (req, res) => {
    try {
        const { username, voiceData } = req.body;
        if (!username || !voiceData) return res.json({ success: false, message: 'username and voiceData required' });

        const [rows] = await pool.query('SELECT * FROM users WHERE username = ?', [username]);
        if (rows.length === 0) {
            await logLoginAttempt(null, username, 'voice', false, 'User not found');
            return res.json({ success: false, message: 'User not found' });
        }
        const user = rows[0];

        if (!user.voice_data) {
            await logLoginAttempt(user.id, username, 'voice', false, 'No voice data registered');
            return res.json({ success: false, message: 'No voice data registered for this user' });
        }

        // very simple demo check
        const matched = compareVoiceStrings(voiceData, user.voice_data);
        if (matched) {
            await pool.query('UPDATE users SET last_login = NOW() WHERE id = ?', [user.id]);
            await logLoginAttempt(user.id, username, 'voice', true, 'Success');

            console.log(`✅ Voice login success for ${username}`);
            res.json({
                success: true,
                user: { id: user.id, username: user.username, email: user.email, lastLogin: user.last_login }
            });
        } else {
            await logLoginAttempt(user.id, username, 'voice', false, 'Voice not matched');
            res.json({ success: false, message: 'Voice authentication failed' });
        }
    } catch (err) {
        console.error('Voice login error:', err);
        res.json({ success: false, message: 'Voice authentication failed' });
    }
});

// Log suspicious login attempt (frontend sometimes calls this when username mismatch happens)
app.post('/api/login/attempt', async (req, res) => {
    try {
        const { username, actualUser, authType, success, reason } = req.body;
        // try find user id for actualUser if provided
        let userId = null;
        if (actualUser) {
            const [rows] = await pool.query('SELECT id FROM users WHERE username = ?', [actualUser]);
            if (rows.length > 0) userId = rows[0].id;
        }
        await logLoginAttempt(userId, username, authType || 'unknown', !!success, reason || null);
        res.json({ success: true });
    } catch (err) {
        console.error('Error logging attempt:', err);
        res.json({ success: false });
    }
});

// Get login history for username
app.get('/api/user/:username/history', async (req, res) => {
    try {
        const username = req.params.username;
        const [rows] = await pool.query('SELECT * FROM login_history WHERE username = ? ORDER BY attempt_time DESC LIMIT 50', [username]);
        res.json({ success: true, history: rows });
    } catch (err) {
        console.error('Error fetching history:', err);
        res.json({ success: false, message: 'Failed to fetch login history' });
    }
});

// Update face data (replace entire face_data with provided sample or array)
app.post('/api/user/:id/update-face', async (req, res) => {
    try {
        const id = req.params.id;
        const { faceData, faceSamples } = req.body;
        let toStore = null;
        if (faceSamples && Array.isArray(faceSamples) && faceSamples.length > 0) {
            toStore = JSON.stringify(faceSamples);
        } else if (faceData) {
            toStore = JSON.stringify([faceData]);
        } else {
            return res.json({ success: false, message: 'No face data provided' });
        }

        const [result] = await pool.query('UPDATE users SET face_data = ? WHERE id = ?', [toStore, id]);
        if (result.affectedRows === 0) return res.json({ success: false, message: 'User not found' });

        res.json({ success: true, message: 'Face data updated successfully' });
    } catch (err) {
        console.error('Error updating face data:', err);
        res.json({ success: false, message: 'Failed to update face data' });
    }
});

// Update voice data
app.post('/api/user/:id/update-voice', async (req, res) => {
    try {
        const id = req.params.id;
        const { voiceData } = req.body;
        if (!voiceData) return res.json({ success: false, message: 'No voice data provided' });

        const [result] = await pool.query('UPDATE users SET voice_data = ? WHERE id = ?', [voiceData, id]);
        if (result.affectedRows === 0) return res.json({ success: false, message: 'User not found' });

        res.json({ success: true, message: 'Voice data updated successfully' });
    } catch (err) {
        console.error('Error updating voice data:', err);
        res.json({ success: false, message: 'Failed to update voice data' });
    }
});

// Delete user (improved with checks)
app.delete('/api/user/:id', async (req, res) => {
    try {
        const id = req.params.id;
        const [rows] = await pool.query('SELECT username FROM users WHERE id = ?', [id]);
        if (rows.length === 0) {
            console.log(`❌ Delete failed - user not found (ID: ${id})`);
            return res.json({ success: false, message: 'User does not exist' });
        }
        const username = rows[0].username;
        const [result] = await pool.query('DELETE FROM users WHERE id = ?', [id]);
        if (result.affectedRows === 0) {
            return res.json({ success: false, message: 'Delete failed. No row deleted.' });
        }
        console.log(`✅ User deleted: ${username} (ID: ${id})`);
        res.json({ success: true, message: 'User deleted successfully' });
    } catch (err) {
        console.error('Error deleting user:', err);
        res.json({ success: false, message: 'Failed to delete user: ' + err.message });
    }
});

/***********************
 * Start server after DB init
 ***********************/
initializeDatabase()
    .then(() => {
        app.listen(PORT, () => {
            console.log(`🚀 Server running at http://localhost:${3000}`);
            console.log(`📡 API base: http://localhost:${3000}/api`);
        });
    })
    .catch(err => {
        console.error('Failed to initialize DB, exiting', err);
        process.exit(1);
    });

/***********************
 * Graceful shutdown
 ***********************/
process.on('SIGINT', async () => {
    console.log('\n🛑 Shutting down server...');
    try {
        if (pool) await pool.end();
    } catch (e) { /* ignore */ }
    process.exit(0);
});
