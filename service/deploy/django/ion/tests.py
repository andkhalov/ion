"""Тесты страницы /ion/: вход обязателен, доступ — сотрудникам и группе «ion», недоступный модуль → 503;
страница — шаблон сайта с фрагментом модуля; прокси передаёт строку запроса и для POST."""
from unittest import mock

from django.contrib.auth.models import Group, User
from django.test import TestCase, override_settings


@override_settings(ION_API_URL="http://127.0.0.1:9", ION_API_TOKEN="t", ION_API_TIMEOUT=2)
class IonAccessTests(TestCase):
    def setUp(self):
        self.plain = User.objects.create_user("plain", password="p")
        self.member = User.objects.create_user("member", password="p")
        self.member.groups.add(Group.objects.get_or_create(name="ion")[0])
        self.staff = User.objects.create_user("staff", password="p", is_staff=True)

    def test_anonymous_redirects_to_login(self):
        for url in ("/ion/", "/ion/api/health"):
            r = self.client.get(url)
            self.assertEqual(r.status_code, 302, url)
            self.assertIn("login", r["Location"])

    def test_user_without_access_forbidden(self):
        self.client.force_login(self.plain)
        self.assertEqual(self.client.get("/ion/").status_code, 403)
        self.assertEqual(self.client.get("/ion/api/recent").status_code, 403)

    def test_member_and_staff_reach_proxy(self):
        for u in (self.member, self.staff):
            self.client.force_login(u)
            r = self.client.get("/ion/api/health")
            self.assertEqual(r.status_code, 503)       # модуль на закрытом порту — ответ прокси, не 404
            self.assertIn("недоступен", r.content.decode())

    def test_put_not_allowed(self):
        self.client.force_login(self.staff)
        self.assertEqual(self.client.put("/ion/api/analyze").status_code, 405)

    def test_page_in_site_template_with_module_fragment(self):
        self.client.force_login(self.member)
        fake = mock.Mock(status_code=200, text='<div class="ion-app" id="ion-app">фрагмент</div>')
        fake.raise_for_status.return_value = None
        with mock.patch("ion.views.requests.get", return_value=fake) as g:
            r = self.client.get("/ion/")
        self.assertEqual(r.status_code, 200)
        html = r.content.decode()
        self.assertIn("site-header", html)                    # шапка сайта (base.html)
        self.assertIn('id="ion-app">фрагмент', html)          # фрагмент модуля без экранирования
        self.assertIn("csrftoken", r.cookies)
        self.assertTrue(g.call_args.args[0].endswith("/api/ui"))
        self.assertEqual(g.call_args.kwargs["headers"], {"Authorization": "Bearer t"})

    def test_page_when_module_down(self):
        self.client.force_login(self.staff)
        r = self.client.get("/ion/")
        self.assertEqual(r.status_code, 503)
        self.assertIn("не отвечает", r.content.decode())
        self.assertIn("site-header", r.content.decode())

    def test_post_forwards_query_string(self):
        self.client.force_login(self.member)
        fake = mock.Mock(status_code=200, content=b'{"results": [], "skipped": []}', headers={"Content-Type": "application/json"})
        with mock.patch("ion.views.requests.post", return_value=fake) as p:
            r = self.client.post("/ion/api/samples/analyze?fmt=digisonde-rsf&sid=X1")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(p.call_args.args[0].endswith("/api/samples/analyze"))
        self.assertEqual(p.call_args.kwargs["params"].dict(), {"fmt": "digisonde-rsf", "sid": "X1"})
        self.assertIsNone(p.call_args.kwargs["files"])
