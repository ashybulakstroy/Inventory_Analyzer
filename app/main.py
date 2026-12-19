from pathlib import Path
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from app.database.db import ROOT
from app import web, analytics, monitoring, reporting, cases, training
from app import ocr as ocr_module

app=FastAPI(title='Inventory Analyzer')
# module API endpoints (each module has its own prefix)
app.include_router(web.router, prefix='/api')
app.include_router(ocr_module.router, prefix='/api')
app.include_router(analytics.router, prefix='/api')
app.include_router(monitoring.router, prefix='/api')
app.include_router(reporting.router, prefix='/api')
app.include_router(cases.router, prefix='/api')
app.include_router(training.router, prefix='/api')

app.mount('/static', StaticFiles(directory=ROOT/'app/static'), name='static')

def page():
    return FileResponse(ROOT/'app/static/index.html', headers={'Cache-Control':'no-store, no-cache, must-revalidate, max-age=0','Pragma':'no-cache','Expires':'0'})

# section pages (one business-process focus per page)
@app.get('/')
def home(): return page()

@app.get('/import')
def import_page(): return page()

@app.get('/monitoring')
def monitoring_page(): return page()

@app.get('/analytics')
def analytics_page(): return page()

@app.get('/rev')
def rev_page(): return page()

@app.get('/reporting')
def reporting_page(): return page()


@app.get('/training')
def training_page():
    return FileResponse(ROOT/'app/static/training.html', headers={'Cache-Control':'no-store'})
