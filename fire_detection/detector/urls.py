from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('camera/', views.camera_feed, name='camera'),
    path('start_detection/', views.start_detection_view, name='start_detection'),
    path('stop_detection/', views.stop_detection_view, name='stop_detection'),
    path('enable_detection/', views.enable_detection_view, name='enable_detection'),
    path('disable_detection/', views.disable_detection_view, name='disable_detection'),
    path('get_alerts/', views.get_alerts_view, name='get_alerts'),
    path('get_latest_snapshot/', views.get_latest_snapshot_view, name='get_latest_snapshot'),
    path('upload_image/', views.upload_image_view, name='upload_image'),
    path('download_pdf/', views.download_pdf_view, name='download_pdf'),
]
