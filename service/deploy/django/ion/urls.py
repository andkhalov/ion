from django.urls import path, re_path

from . import views

app_name = "ion"
urlpatterns = [
    path("", views.page, name="page"),
    re_path(r"^api/(?P<rest>.+)$", views.api, name="api"),
]
