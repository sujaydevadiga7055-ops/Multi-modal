import { clerkMiddleware, createRouteMatcher } from "@clerk/nextjs/server";
import { NextResponse, type NextRequest, type NextFetchEvent } from "next/server";

const isAuthPage = createRouteMatcher(["/sign-in(.*)", "/sign-up(.*)"]);
const userHeader = "x-deepshield-user";
const tokenHeader = "x-deepshield-proxy-token";

function forwardedHeaders(request: NextRequest) {
  const headers = new Headers(request.headers);
  headers.delete(userHeader);
  headers.delete(tokenHeader);
  return headers;
}

const protect = clerkMiddleware(async (auth, request) => {
  if (isAuthPage(request)) return;

  const { userId, redirectToSignIn } = await auth();
  if (!request.nextUrl.pathname.startsWith("/api/")) {
    if (!userId) return redirectToSignIn();
    return;
  }
  if (!userId) {
    return NextResponse.json({ detail: "Sign in to continue." }, { status: 401 });
  }

  const headers = forwardedHeaders(request);
  headers.delete("authorization");
  headers.delete("cookie");
  headers.set(userHeader, userId);
  headers.set(tokenHeader, process.env.DEEPSHIELD_AUTH_PROXY_TOKEN!);
  const response = NextResponse.next({ request: { headers } });
  response.headers.set("Cache-Control", "private, no-store");
  return response;
}, {
  signInUrl: "/sign-in",
  signUpUrl: "/sign-up",
  authorizedParties: process.env.DEEPSHIELD_AUTH_ORIGIN
    ? [process.env.DEEPSHIELD_AUTH_ORIGIN]
    : undefined,
});

export function proxy(request: NextRequest, event: NextFetchEvent) {
  if (process.env.DEEPSHIELD_AUTH_MODE === "local" || process.env.DEEPSHIELD_REQUIRE_AUTH !== "1") {
    return NextResponse.next({ request: { headers: forwardedHeaders(request) } });
  }
  if (!process.env.NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY || !process.env.CLERK_SECRET_KEY ||
      !process.env.DEEPSHIELD_AUTH_ORIGIN ||
      (process.env.DEEPSHIELD_AUTH_PROXY_TOKEN?.length ?? 0) < 32) {
    return NextResponse.json({ detail: "Authentication setup is incomplete." }, { status: 503 });
  }
  return protect(request, event);
}

export const config = {
  matcher: ["/", "/api/:path*", "/sign-in/:path*", "/sign-up/:path*"],
};
