from fastapi import FastAPI, Request, HTTPException, Depends, status
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
import sqlite3
import os
import json

BASE_DIR = os.path.dirname(__file__)
DB_PATH = os.path.join(BASE_DIR, 'app.db')
SCHEMA_PATH = os.path.join(BASE_DIR, 'app_schema.sql')

app = FastAPI(title='Logistics Dashboard API')

# Allow local dev origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

app.mount('/static', StaticFiles(directory=os.path.join(BASE_DIR, 'static')), name='static')


def render_template_file(filename: str):
    path = os.path.join(BASE_DIR, 'templates', filename)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail='Template not found')
    with open(path, 'r', encoding='utf-8') as f:
        return HTMLResponse(f.read())


def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    if not os.path.exists(DB_PATH):
        print('Initializing database...')
        with open(SCHEMA_PATH, 'r', encoding='utf-8') as f:
            sql = f.read()
        conn = sqlite3.connect(DB_PATH)
        conn.executescript(sql)
        conn.commit()
        conn.close()


@app.on_event('startup')
def startup_event():
    init_db()


def row_to_dict(row):
    return {k: row[k] for k in row.keys()} if row is not None else None


@app.get('/', response_class=HTMLResponse)
def root(request: Request):
    return render_template_file('dashboard.html')


# Template routes
@app.get('/dashboard', response_class=HTMLResponse)
def dashboard(request: Request):
    return render_template_file('dashboard.html')


@app.get('/analytics', response_class=HTMLResponse)
def analytics(request: Request):
    return render_template_file('analytics.html')


@app.get('/logistics', response_class=HTMLResponse)
def logistics(request: Request):
    return render_template_file('logistics.html')


@app.get('/inventory', response_class=HTMLResponse)
def inventory(request: Request):
    return render_template_file('inventory.html')


@app.get('/supplier', response_class=HTMLResponse)
def supplier(request: Request):
    return render_template_file('supplier.html')


@app.get('/ai-intelligence', response_class=HTMLResponse)
def ai_intelligence(request: Request):
    return render_template_file('aiintelligence.html')


@app.get('/warehouse-ai', response_class=HTMLResponse)
def warehouse_ai(request: Request):
    return render_template_file('warehouseai.html')


### API Endpoints ###

@app.get('/api/shipments')
def api_get_shipments():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute('SELECT * FROM Shipments')
    rows = cur.fetchall()
    conn.close()
    return JSONResponse([row_to_dict(r) for r in rows])


@app.get('/api/shipments/{shipment_id}')
def api_get_shipment(shipment_id: int):
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute('SELECT * FROM Shipments WHERE id=?', (shipment_id,))
    row = cur.fetchone()
    if not row:
        raise HTTPException(status_code=404, detail='Shipment not found')
    # get milestones
    cur.execute('SELECT * FROM ShipmentMilestones WHERE shipment_id=? ORDER BY timestamp', (shipment_id,))
    milestones = [row_to_dict(r) for r in cur.fetchall()]
    conn.close()
    data = row_to_dict(row)
    data['milestones'] = milestones
    return JSONResponse(data)


@app.get('/api/analytics/financials')
def api_financials():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute('SELECT month, revenue, cost, profit FROM FinancialMetrics ORDER BY month')
    rows = [row_to_dict(r) for r in cur.fetchall()]
    conn.close()
    return JSONResponse(rows)


@app.get('/api/analytics/categories')
def api_categories():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute('SELECT category, revenue_amount FROM CategoryRevenue')
    rows = [row_to_dict(r) for r in cur.fetchall()]
    conn.close()
    return JSONResponse(rows)


@app.get('/api/analytics/kpis')
def api_kpis():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute('SELECT name, current_value, target_value, trend_value FROM SupplyChainKPIs')
    rows = [row_to_dict(r) for r in cur.fetchall()]
    conn.close()
    return JSONResponse(rows)


@app.get('/api/analytics/regions')
def api_regions():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute('SELECT region, sales_amount, progress_percentage FROM RegionalSales')
    rows = [row_to_dict(r) for r in cur.fetchall()]
    conn.close()
    return JSONResponse(rows)


@app.get('/api/ai/recommendations')
def api_ai_recommendations():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute('SELECT id, description, status, link_action FROM AIRecommendations')
    rows = [row_to_dict(r) for r in cur.fetchall()]
    conn.close()
    return JSONResponse(rows)


### Simple auth mock endpoints ###
@app.post('/api/auth/login')
async def api_login(payload: dict):
    # Very small mock — in production use secure password verification and JWT
    email = payload.get('email')
    password = payload.get('password')
    if email == 'admin@example.com' and password == 'password':
        return JSONResponse({'token': 'mock-token', 'user': {'id': 1, 'name': 'Admin User', 'role': 'admin'}})
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail='Invalid credentials')


@app.get('/api/auth/me')
def api_me(token: str = ''):
    # Mock validation
    if token == 'mock-token':
        return JSONResponse({'id': 1, 'name': 'Admin User', 'email': 'admin@example.com', 'role': 'admin'})
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail='Unauthorized')


if __name__ == '__main__':
    import uvicorn
    uvicorn.run('app:app', host='0.0.0.0', port=8000, reload=True)
