(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                         Version see PasLLM.Version.inc                     *
 ******************************************************************************
 *                                   License                                  *
 *============================================================================*
 *                                                                            *
 * It is dual-licensed under the terms of the AGPL 3.0 license and            *
 * a commercial license for proprietary use. See the license.txt file in the  *
 * project root for details.                                                  *
 *                                                                            *
 ******************************************************************************
 *                               AGPL 3.0 license                             *
 *============================================================================*
 *                                                                            *
 * PasLLM - A LLM interference engine                                         *
 * Copyright (C) 2025-2025, Benjamin Rosseaux (benjamin@rosseaux.com)         *
 *                                                                            *
 *  This program is free software: you can redistribute it and/or modify      *
 *  it under the terms of the GNU Affero General Public License as published  *
 *  by the Free Software Foundation, either version 3 of the License, or      *
 *  (at your option) any later version.                                       *
 *                                                                            *
 *  This program is distributed in the hope that it will be useful,           *
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of            *
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the             *
 *  GNU Affero General Public License for more details.                       *
 *                                                                            *
 *  You should have received a copy of the GNU Affero General Public License  *
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.    *
 *                                                                            *
 ******************************************************************************
 *                              Commercial license                            *
 *============================================================================*
 *                                                                            *
 * Contact the author (benjamin@rosseaux.com) for details, as it is custom    *
 * for every use case.                                                        *
 *                                                                            *
 ******************************************************************************
 *                  General guidelines for code contributors                  *
 *============================================================================*
 *                                                                            *
 * 1. Make sure you are legally allowed to make a contribution under the same *
 *    license(s).                                                             *
 * 2. The license headers goes at the top of each source file, with           *
 *    appropriate copyright notice.                                           *
 * 3. After a pull request, check the status of your pull request on          *
      http://github.com/BeRo1985/PasLLM                                       *
 * 4. Write code, which is compatible with Delphi >=11.2 and FreePascal       *
 *    >= 3.3.1                                                                *
 * 5. Don't use Delphi-only, FreePascal-only or Lazarus-only libraries/units, *
 *    but if needed, make it out-ifdef-able.                                  *
 * 6. No use of third-party libraries/units as possible, but if needed, make  *
 *    it out-ifdef-able.                                                      *
 * 7. Try to use const when possible.                                         *
 * 8. Make sure to comment out writeln, used while debugging.                 *
 * 9. Make sure the code compiles on 32-bit and 64-bit platforms (x86-32,     *
 *    x86-64, ARM, ARM64, etc.).                                              *
 * 10. Make sure the code runs on platforms with weak and strong memory       *
 *     models without any issues.                                             *
 *                                                                            *
 ******************************************************************************)
unit PasLLM.Hub;
{$i PasLLM.inc}

// Downloads from model repositories of the Hugging Face Hub over HTTP/1.1, in plain text or over TLS 1.3. The files
// of a revision come from the tree API, with all folders and over every page of the listing. Each file comes from its
// resolve URL, through the redirects to the storage host, into a part file beside its target. A later attempt or run
// continues the part file with a range request. The part file replaces the target in one step, and only once its size
// and its hash match the listing: the SHA-256 of the LFS object for a file in LFS, the git blob SHA-1 for any other
// file. A target that matches the listing already stays as it is.
//
// The files land under Directory with the paths they have in the repository; an empty Directory is the current
// directory. Endpoint and Token start from the environment variables HF_ENDPOINT and HF_TOKEN where these are set.

interface

uses SysUtils,
     Classes,
     PasLLM.Types,
     RNL;

type { EPasLLMHub }

     // A listing or a download that failed; the message names the repository, the revision, the file where there is
     // one and the reason
     EPasLLMHub=class(Exception)
      private
       fStatusCode:TPasLLMInt32;
      public
       constructor Create(const aMessage:string;const aStatusCode:TPasLLMInt32=0); reintroduce;
       destructor Destroy; override;
       // The HTTP status of the response that failed, zero where no response decided it
       property StatusCode:TPasLLMInt32 read fStatusCode;
     end;

     // A downloaded file whose size or hash differs from the listing. Its part file is gone and its target unchanged.
     EPasLLMHubIntegrity=class(EPasLLMHub);

     // Cancelled through the progress callback. The part file stays for the next download to continue.
     EPasLLMHubCancelled=class(EPasLLMHub);

     // A file of a repository as the tree listing describes it
     TPasLLMHubFile=record
      // Relative to the root of the repository, with slashes between the folders
      Path:TPasLLMUTF8String;
      Size:TPasLLMInt64;
      // The git blob SHA-1 in hexadecimal digits; for a file in LFS that of its pointer
      OID:TPasLLMUTF8String;
      // The SHA-256 of a file in LFS in lower case hexadecimal digits, empty for any other file
      SHA256:TPasLLMUTF8String;
     end;
     PPasLLMHubFile=^TPasLLMHubFile;

     TPasLLMHubFileDynamicArray=array of TPasLLMHubFile;

     TPasLLMHub=class;

     // Called while a file arrives and once it is there: the bytes of the file so far and in all, and the same over all
     // files of the download. The counts go back where a server sends a file again from its start. Return false to
     // cancel.
     TPasLLMHubProgress=function(const aSender:TPasLLMHub;const aFile:TPasLLMHubFile;
                                 const aFileDone,aFileTotal,aDone,aTotal:TPasLLMInt64):boolean of object;

     { TPasLLMHub }

     // A client of the Hugging Face Hub for one thread at a time
     TPasLLMHub=class
      private
       fEndpoint:TPasLLMUTF8String;
       fToken:TPasLLMUTF8String;
       fRevision:TPasLLMUTF8String;
       fDirectory:TPasLLMUTF8String;
       fIncludes:TPasLLMUTF8StringDynamicArray;
       fCountIncludes:TPasLLMInt32;
       fTrustedCertificateFile:TPasLLMUTF8String;
       fTimeout:TPasLLMInt32;
       fMaximumAttempts:TPasLLMInt32;
       fOnProgress:TPasLLMHubProgress;
       fClient:TRNLHTTPClient;
       fTrustStore:TRNLX509TrustStore;
       fCurrentFile:TPasLLMHubFile;
       fDoneBefore:TPasLLMInt64;
       fTotal:TPasLLMInt64;
       procedure Connect;
       procedure Disconnect;
       function BaseURL:TRNLRawByteString;
       function RequestHeaders:TRNLRawByteString;
       function Describe(const aRepository,aPath:TPasLLMUTF8String):string;
       function StatusText(const aResponse:TRNLHTTPResponse):string;
       procedure ClientProgress(const aSender:TObject;const aReceived,aTotal:TPasLLMInt64;var aCancel:boolean);
       procedure Report(const aRepository:TPasLLMUTF8String;const aFile:TPasLLMHubFile);
       function ListFiles(const aRepository:TPasLLMUTF8String):TPasLLMHubFileDynamicArray;
       procedure FetchFile(const aRepository:TPasLLMUTF8String;const aFile:TPasLLMHubFile);
      public
       constructor Create;
       destructor Destroy; override;
       // A pattern with * for any run of characters, slashes included, and ? for one character. A path is selected
       // when one of the patterns matches all of it, and every path is while there is no pattern.
       procedure AddInclude(const aPattern:TPasLLMUTF8String);
       procedure ClearIncludes;
       function Matches(const aPath:TPasLLMUTF8String):boolean;
       // Every file of the revision of a repository ("owner/name"), in all its folders
       function List(const aRepository:TPasLLMUTF8String):TPasLLMHubFileDynamicArray;
       // The files of a listing that the patterns select
       function Select(const aFiles:TPasLLMHubFileDynamicArray):TPasLLMHubFileDynamicArray;
       // Where a file of the listing lands; raises for a path that would lead out of Directory
       function LocalFileName(const aFile:TPasLLMHubFile):TPasLLMUTF8String;
       // One file of the listing of a repository
       procedure DownloadFile(const aRepository:TPasLLMUTF8String;const aFile:TPasLLMHubFile);
       // The files of the revision of a repository that the patterns select, which it returns
       function Download(const aRepository:TPasLLMUTF8String):TPasLLMHubFileDynamicArray;
       // https://huggingface.co unless HF_ENDPOINT names another
       property Endpoint:TPasLLMUTF8String read fEndpoint write fEndpoint;
       // The access token for gated and private repositories, from HF_TOKEN where set. It goes to the endpoint as a
       // bearer token and never to the storage hosts the endpoint redirects to.
       property Token:TPasLLMUTF8String read fToken write fToken;
       // A branch, a tag or a commit, main by default
       property Revision:TPasLLMUTF8String read fRevision write fRevision;
       property Directory:TPasLLMUTF8String read fDirectory write fDirectory;
       // Certificates trusted for HTTPS next to the roots of the system
       property TrustedCertificateFile:TPasLLMUTF8String read fTrustedCertificateFile write fTrustedCertificateFile;
       // Milliseconds for connecting and for every read and write
       property Timeout:TPasLLMInt32 read fTimeout write fTimeout;
       // Attempts per file; every attempt after a broken connection, a timeout or a server error continues the part
       // file
       property MaximumAttempts:TPasLLMInt32 read fMaximumAttempts write fMaximumAttempts;
       property OnProgress:TPasLLMHubProgress read fOnProgress write fOnProgress;
     end;

implementation

uses {$ifdef windows}Windows,{$endif}
     TypInfo,
     PasJSON;

const DefaultEndpoint='https://huggingface.co';
      UserAgent='PasLLM-Hub/1.0';
      // Bytes read at once to hash a file on disk
      HashBufferSize=1048576;

// Lower case hexadecimal digits of bytes
function HexDigits(const aData;const aSize:TPasLLMSizeInt):TPasLLMUTF8String;
const Digits:array[0..15] of AnsiChar='0123456789abcdef';
var Index:TPasLLMSizeInt;
    Bytes:PPasLLMUInt8Array;
    Value:TPasLLMUInt8;
begin
 Bytes:=@aData;
 SetLength(result,aSize*2);
 for Index:=0 to aSize-1 do begin
  Value:=Bytes^[Index];
  result[(Index*2)+1]:=Digits[Value shr 4];
  result[(Index*2)+2]:=Digits[Value and 15];
 end;
end;

// Whether a text is a number of hexadecimal digits of the given length
function IsHex(const aText:TPasLLMUTF8String;const aLength:TPasLLMSizeInt):boolean;
var Index:TPasLLMSizeInt;
begin
 result:=length(aText)=aLength;
 if result then begin
  for Index:=1 to length(aText) do begin
   if not (aText[Index] in ['0'..'9','a'..'f','A'..'F']) then begin
    result:=false;
    break;
   end;
  end;
 end;
end;

// The parameters of a link in a Link header in lower case and without blanks
function LinkParameters(const aText:TRNLRawByteString):TRNLRawByteString;
var Index,Count:TPasLLMSizeInt;
    Character:AnsiChar;
begin
 SetLength(result,length(aText));
 Count:=0;
 for Index:=1 to length(aText) do begin
  Character:=aText[Index];
  if Character in ['A'..'Z'] then begin
   Character:=AnsiChar(ord(Character)+32);
  end;
  if not (Character in [#9,' ']) then begin
   inc(Count);
   result[Count]:=Character;
  end;
 end;
 SetLength(result,Count);
end;

// Percent-encodes UTF-8 text for a URL: every byte but the unreserved characters of RFC 3986 and, where asked, the
// slash
function EncodeURLComponent(const aText:TPasLLMUTF8String;const aKeepSlashes:boolean):TRNLRawByteString;
const Digits:array[0..15] of AnsiChar='0123456789ABCDEF';
var Index,Count:TPasLLMSizeInt;
    Character:AnsiChar;
begin
 SetLength(result,length(aText)*3);
 Count:=0;
 for Index:=1 to length(aText) do begin
  Character:=AnsiChar(aText[Index]);
  if (Character in ['A'..'Z','a'..'z','0'..'9','-','.','_','~']) or (aKeepSlashes and (Character='/')) then begin
   inc(Count);
   result[Count]:=Character;
  end else begin
   result[Count+1]:='%';
   result[Count+2]:=Digits[ord(Character) shr 4];
   result[Count+3]:=Digits[ord(Character) and 15];
   inc(Count,3);
  end;
 end;
 SetLength(result,Count);
end;

// Whether a pattern matches all of a text: * stands for any run of characters, ? for one UTF-8 character
function GlobMatches(const aPattern,aText:TPasLLMUTF8String):boolean;
var PatternIndex,TextIndex,StarIndex,MarkIndex:TPasLLMSizeInt;
begin

 PatternIndex:=1;
 TextIndex:=1;
 StarIndex:=0;
 MarkIndex:=0;
 while TextIndex<=length(aText) do begin

  if (PatternIndex<=length(aPattern)) and (aPattern[PatternIndex]='?') then begin

   // One character, with the continuation bytes of its UTF-8 sequence
   inc(PatternIndex);
   inc(TextIndex);
   while (TextIndex<=length(aText)) and ((ord(aText[TextIndex]) and $c0)=$80) do begin
    inc(TextIndex);
   end;

  end else if (PatternIndex<=length(aPattern)) and (aPattern[PatternIndex]='*') then begin

   // A star first matches nothing and takes one more character on every way back to it
   StarIndex:=PatternIndex;
   MarkIndex:=TextIndex;
   inc(PatternIndex);

  end else if (PatternIndex<=length(aPattern)) and (aPattern[PatternIndex]=aText[TextIndex]) then begin
   inc(PatternIndex);
   inc(TextIndex);
  end else if StarIndex>0 then begin
   PatternIndex:=StarIndex+1;
   inc(MarkIndex);
   TextIndex:=MarkIndex;
  end else begin
   result:=false;
   exit;
  end;

 end;

 while (PatternIndex<=length(aPattern)) and (aPattern[PatternIndex]='*') do begin
  inc(PatternIndex);
 end;
 result:=PatternIndex>length(aPattern);

end;

// Whether a path of a listing stays below the folder it lands in: relative, without empty, "." or ".." folders, and
// without backslashes, colons or control characters
function IsSafePath(const aPath:TPasLLMUTF8String):boolean;
var Index,Start:TPasLLMSizeInt;
    Segment:TPasLLMUTF8String;
begin

 result:=false;
 if length(aPath)=0 then begin
  exit;
 end;
 for Index:=1 to length(aPath) do begin
  if ((ord(aPath[Index])<32) or (aPath[Index]='\')) or (aPath[Index]=':') then begin
   exit;
  end;
 end;

 Start:=1;
 for Index:=1 to length(aPath)+1 do begin
  if (Index>length(aPath)) or (aPath[Index]='/') then begin
   Segment:=copy(aPath,Start,Index-Start);
   if ((length(Segment)=0) or (Segment='.')) or (Segment='..') then begin
    exit;
   end;
   Start:=Index+1;
  end;
 end;
 result:=true;

end;

// The ID of a repository: a name, or an owner and a name, of letters, digits, dots, dashes and underscores
procedure CheckRepository(const aRepository:TPasLLMUTF8String);
var Index,Slashes:TPasLLMSizeInt;
    Valid:boolean;
begin
 Valid:=(((length(aRepository)>0) and (aRepository[1]<>'/')) and (aRepository[length(aRepository)]<>'/')) and
        (pos(TPasLLMUTF8String('..'),aRepository)=0);
 Slashes:=0;
 for Index:=1 to length(aRepository) do begin
  if aRepository[Index]='/' then begin
   inc(Slashes);
  end else if not (aRepository[Index] in ['A'..'Z','a'..'z','0'..'9','-','.','_']) then begin
   Valid:=false;
  end;
 end;
 if (not Valid) or (Slashes>1) then begin
  raise EPasLLMHub.Create(('Not a repository ID: "'+string(aRepository))+'"');
 end;
end;

// The size of a file, -1 where there is none
function LocalFileSize(const aFileName:string):TPasLLMInt64;
var SearchRec:TSearchRec;
begin
 result:=-1;
 if FindFirst(aFileName,faAnyFile,SearchRec)=0 then begin
  try
   if (SearchRec.Attr and faDirectory)=0 then begin
    result:=SearchRec.Size;
   end;
  finally
   SysUtils.FindClose(SearchRec);
  end;
 end;
end;

// The SHA-256 of a file, or its git blob SHA-1 (over "blob", a space, the size in decimal digits, a zero byte and the
// content), in lower case hexadecimal digits
function HashFile(const aFileName:string;const aGitBlob:boolean):TPasLLMUTF8String;
var Stream:TFileStream;
    Buffer:TPasLLMUInt8DynamicArray;
    SHA256:TRNLSHA256Context;
    SHA1:TRNLSHA1Context;
    SHA256Hash:TRNLSHA256Hash;
    SHA1Hash:TRNLSHA1Hash;
    Header:TRNLRawByteString;
    Size:TPasLLMSizeInt;
begin

 SetLength(Buffer,HashBufferSize);
 SHA256.Initialize;
 SHA1.Initialize;
 Stream:=TFileStream.Create(aFileName,fmOpenRead or fmShareDenyWrite);
 try
  if aGitBlob then begin
   Header:=('blob '+TRNLRawByteString(IntToStr(Stream.Size)))+#0;
   SHA1.Update(Header[1],length(Header));
  end;
  repeat
   Size:=Stream.Read(Buffer[0],length(Buffer));
   if Size>0 then begin
    if aGitBlob then begin
     SHA1.Update(Buffer[0],Size);
    end else begin
     SHA256.Update(Buffer[0],Size);
    end;
   end;
  until Size<=0;
 finally
  FreeAndNil(Stream);
 end;

 if aGitBlob then begin
  SHA1.Finalize(SHA1Hash);
  result:=HexDigits(SHA1Hash,SizeOf(TRNLSHA1Hash));
 end else begin
  SHA256.Finalize(SHA256Hash);
  result:=HexDigits(SHA256Hash,SizeOf(TRNLSHA256Hash));
 end;

end;

// Whether a file on disk is the file of the listing: its size, then its SHA-256 for a file in LFS or its git blob
// SHA-1 for any other file the listing gives one for
function Verified(const aFileName:string;const aFile:TPasLLMHubFile):boolean;
begin
 result:=LocalFileSize(aFileName)=aFile.Size;
 if result then begin
  if length(aFile.SHA256)>0 then begin
   result:=HashFile(aFileName,false)=aFile.SHA256;
  end else if IsHex(aFile.OID,40) then begin
   result:=HashFile(aFileName,true)=TPasLLMUTF8String(LowerCase(string(aFile.OID)));
  end;
 end;
end;

// Deletes a file where there is one
procedure DiscardFile(const aFileName:string);
begin
 if FileExists(aFileName) and not SysUtils.DeleteFile(aFileName) then begin
  raise EPasLLMHub.Create('Could not delete '+aFileName);
 end;
end;

// Moves a part file onto its target in one step that replaces a target already there: rename on POSIX systems,
// MoveFileEx with MOVEFILE_REPLACE_EXISTING on Windows. The target stays as it was where the step fails.
procedure MoveOnto(const aSource,aTarget:string);
var Moved:boolean;
begin
 {$ifdef windows}
 Moved:=MoveFileExW(PWideChar(UnicodeString(aSource)),PWideChar(UnicodeString(aTarget)),
                    MOVEFILE_REPLACE_EXISTING or MOVEFILE_WRITE_THROUGH);
 {$else}
 Moved:=SysUtils.RenameFile(aSource,aTarget);
 {$endif}
 if not Moved then begin
  raise EPasLLMHub.Create((('Could not move '+aSource)+' onto ')+aTarget);
 end;
end;

// The target of the link with rel="next" in a Link header (RFC 8288), resolved against the URL of the response; empty
// where there is none
function NextPageURL(const aLink,aBaseURL:TRNLRawByteString):TRNLRawByteString;
var Rest,Target,Parameters:TRNLRawByteString;
    Start,Stop,Next:TPasLLMSizeInt;
begin

 result:='';
 Rest:=aLink;
 repeat

  // The URL between angle brackets, then its parameters up to the next URL
  Start:=pos(TRNLRawByteString('<'),Rest);
  if Start=0 then begin
   break;
  end;
  Rest:=copy(Rest,Start+1,length(Rest)-Start);
  Stop:=pos(TRNLRawByteString('>'),Rest);
  if Stop=0 then begin
   break;
  end;
  Target:=copy(Rest,1,Stop-1);
  Rest:=copy(Rest,Stop+1,length(Rest)-Stop);
  Next:=pos(TRNLRawByteString('<'),Rest);
  if Next=0 then begin
   Next:=length(Rest)+1;
  end;
  Parameters:=LinkParameters(copy(Rest,1,Next-1));

  if (pos(TRNLRawByteString('rel="next"'),Parameters)>0) or (pos(TRNLRawByteString('rel=next'),Parameters)>0) then begin
   result:=TRNLHTTPURL.Resolve(aBaseURL,Target);
   break;
  end;

 until false;

end;

// Why a request got no response: the reason of the HTTP client, and for a refused certificate the verdict on it
function TransportFailure(const aResponse:TRNLHTTPResponse):string;
var Verdict:string;
begin
 if aResponse.Result_=RNL_HTTP_RESULT_TLS_FAILED then begin
  if aResponse.CertificateVerdict<>RNL_X509_VERDICT_ACCEPTED then begin
   Verdict:=GetEnumName(TypeInfo(TRNLX509Verdict),ord(aResponse.CertificateVerdict));
   result:=('the certificate of the server was refused ('+copy(Verdict,length('RNL_X509_VERDICT_')+1,length(Verdict)))+')';
  end else if aResponse.TLSAlert<>0 then begin
   result:='the TLS 1.3 handshake failed with alert '+IntToStr(aResponse.TLSAlert);
  end else begin
   result:='the TLS 1.3 handshake failed';
  end;
 end else begin
  result:=string(aResponse.Failure);
 end;
end;

{ EPasLLMHub }

constructor EPasLLMHub.Create(const aMessage:string;const aStatusCode:TPasLLMInt32);
begin
 inherited Create(aMessage);
 fStatusCode:=aStatusCode;
end;

destructor EPasLLMHub.Destroy;
begin
 inherited Destroy;
end;

{ TPasLLMHub }

constructor TPasLLMHub.Create;
begin
 inherited Create;
 fEndpoint:=TPasLLMUTF8String(Trim(SysUtils.GetEnvironmentVariable('HF_ENDPOINT')));
 if length(fEndpoint)=0 then begin
  fEndpoint:=DefaultEndpoint;
 end;
 fToken:=TPasLLMUTF8String(Trim(SysUtils.GetEnvironmentVariable('HF_TOKEN')));
 fRevision:='main';
 fDirectory:='';
 fIncludes:=nil;
 fCountIncludes:=0;
 fTrustedCertificateFile:='';
 fTimeout:=30000;
 fMaximumAttempts:=5;
 fOnProgress:=nil;
 fClient:=nil;
 fTrustStore:=nil;
 fDoneBefore:=0;
 fTotal:=0;
end;

destructor TPasLLMHub.Destroy;
begin
 Disconnect;
 fIncludes:=nil;
 inherited Destroy;
end;

// One HTTP client for all requests of a listing or a download, which keeps the connection to a host between them
procedure TPasLLMHub.Connect;
begin

 // One timeout for connecting and for every read and write, and the redirects to the storage hosts followed
 Disconnect;
 fClient:=TRNLHTTPClient.Create;
 fClient.Timeout:=fTimeout;
 fClient.MaximumRedirects:=10;
 fClient.UserAgent:=UserAgent;

 // Certificates of the caller's own servers next to the roots of the system
 if length(fTrustedCertificateFile)>0 then begin
  fTrustStore:=TRNLX509TrustStore.Create;
  fTrustStore.AddSystemRoots;
  if fTrustStore.AddFile(string(fTrustedCertificateFile))=0 then begin
   Disconnect;
   raise EPasLLMHub.Create('No certificate in '+string(fTrustedCertificateFile));
  end;
  fClient.UseTrustStore(fTrustStore);
 end;

end;

procedure TPasLLMHub.Disconnect;
begin
 FreeAndNil(fClient);
 FreeAndNil(fTrustStore);
end;

function TPasLLMHub.BaseURL:TRNLRawByteString;
begin
 result:=TRNLRawByteString(fEndpoint);
 while (length(result)>0) and (result[length(result)]='/') do begin
  SetLength(result,length(result)-1);
 end;
end;

// The authorization of every request to the endpoint; the HTTP client drops it on a redirect to another host
function TPasLLMHub.RequestHeaders:TRNLRawByteString;
var Index:TPasLLMSizeInt;
begin
 result:='';
 if length(fToken)>0 then begin
  for Index:=1 to length(fToken) do begin
   if ord(fToken[Index])<=32 then begin
    raise EPasLLMHub.Create('The access token contains spaces or control characters');
   end;
  end;
  result:=('Authorization: Bearer '+TRNLRawByteString(fToken))+#13#10;
 end;
end;

// What a message is about: a file or a whole repository at the revision
function TPasLLMHub.Describe(const aRepository,aPath:TPasLLMUTF8String):string;
begin
 result:=(string(aRepository)+' at revision ')+string(fRevision);
 if length(aPath)>0 then begin
  result:=(('"'+string(aPath))+'" of ')+result;
 end;
end;

// The status of a response with the error message of the Hub, and what a refusal means for the access token
function TPasLLMHub.StatusText(const aResponse:TRNLHTTPResponse):string;
var ErrorMessage:TRNLRawByteString;
begin
 result:=(('HTTP '+IntToStr(aResponse.StatusCode))+' ')+string(aResponse.Reason);
 ErrorMessage:=aResponse.Header('X-Error-Message');
 if length(ErrorMessage)>0 then begin
  result:=((result+' (')+string(ErrorMessage))+')';
 end;
 if (aResponse.StatusCode=401) or (aResponse.StatusCode=403) then begin
  if length(fToken)>0 then begin
   result:=result+', the access token was refused';
  end else begin
   result:=result+', a gated or private repository needs an access token (Token or HF_TOKEN)';
  end;
 end;
end;

// Hands the progress of a body to the callback and passes a cancellation on to the HTTP client
procedure TPasLLMHub.ClientProgress(const aSender:TObject;const aReceived,aTotal:TPasLLMInt64;var aCancel:boolean);
begin
 if assigned(fOnProgress) then begin
  if not fOnProgress(self,fCurrentFile,aReceived,fCurrentFile.Size,fDoneBefore+aReceived,fTotal) then begin
   aCancel:=true;
  end;
 end;
end;

// Reports a file that is complete; a cancellation here stops the download before the next file
procedure TPasLLMHub.Report(const aRepository:TPasLLMUTF8String;const aFile:TPasLLMHubFile);
begin
 if assigned(fOnProgress) then begin
  if not fOnProgress(self,aFile,aFile.Size,aFile.Size,fDoneBefore+aFile.Size,fTotal) then begin
   raise EPasLLMHubCancelled.Create('Download cancelled after '+Describe(aRepository,aFile.Path));
  end;
 end;
end;

procedure TPasLLMHub.AddInclude(const aPattern:TPasLLMUTF8String);
begin
 if length(fIncludes)<=fCountIncludes then begin
  SetLength(fIncludes,(fCountIncludes*2)+16);
 end;
 fIncludes[fCountIncludes]:=aPattern;
 inc(fCountIncludes);
end;

procedure TPasLLMHub.ClearIncludes;
begin
 fIncludes:=nil;
 fCountIncludes:=0;
end;

function TPasLLMHub.Matches(const aPath:TPasLLMUTF8String):boolean;
var Index:TPasLLMInt32;
begin
 result:=fCountIncludes=0;
 for Index:=0 to fCountIncludes-1 do begin
  if GlobMatches(fIncludes[Index],aPath) then begin
   result:=true;
   break;
  end;
 end;
end;

// The listing of the tree API, one page after the other as each response links the next
function TPasLLMHub.ListFiles(const aRepository:TPasLLMUTF8String):TPasLLMHubFileDynamicArray;
var URL,NextURL:TRNLRawByteString;
    Response:TRNLHTTPResponse;
    Body:TMemoryStream;
    Text:TPasLLMRawByteString;
    JSON,Item,LFS:TPasJSONItem;
    Entry:TPasJSONItemObject;
    Count,Index:TPasLLMSizeInt;
    HubFile:PPasLLMHubFile;
begin

 CheckRepository(aRepository);
 result:=nil;
 Count:=0;
 URL:=((((BaseURL+'/api/models/')+TRNLRawByteString(aRepository))+'/tree/')+EncodeURLComponent(fRevision,false))+
      '?recursive=true';
 Body:=TMemoryStream.Create;
 try
  repeat

   // One page, UTF-8 whether or not the response says so
   Body.Clear;
   if not fClient.Request('GET',URL,RequestHeaders,nil,Body,Response) then begin
    raise EPasLLMHub.Create((('Listing of '+Describe(aRepository,''))+' failed: ')+TransportFailure(Response));
   end;
   if Response.StatusCode<>200 then begin
    raise EPasLLMHub.Create((('Listing of '+Describe(aRepository,''))+' failed: ')+StatusText(Response),Response.StatusCode);
   end;
   SetLength(Text,Body.Size);
   if Body.Size>0 then begin
    System.Move(Body.Memory^,Text[1],Body.Size);
   end;
   JSON:=nil;
   try
    JSON:=TPasJSON.Parse(Text,[],TPasJSONEncoding.UTF8);
   except
    on E:Exception do begin
     raise EPasLLMHub.Create((('Listing of '+Describe(aRepository,''))+' is no JSON: ')+E.Message);
    end;
   end;

   try
    if not (JSON is TPasJSONItemArray) then begin
     raise EPasLLMHub.Create(('Listing of '+Describe(aRepository,''))+' is no JSON array');
    end;
    for Index:=0 to TPasJSONItemArray(JSON).Count-1 do begin

     // Files only: a folder has its files in the listing as well
     Item:=TPasJSONItemArray(JSON).Items[Index];
     if not (Item is TPasJSONItemObject) then begin
      raise EPasLLMHub.Create(('Listing of '+Describe(aRepository,''))+' holds an entry that is no JSON object');
     end;
     Entry:=TPasJSONItemObject(Item);
     if TPasJSON.GetString(Entry.Properties['type'],'')<>'file' then begin
      continue;
     end;

     if length(result)<=Count then begin
      SetLength(result,(Count*2)+16);
     end;
     HubFile:=@result[Count];
     inc(Count);
     HubFile^.Path:=TPasJSON.GetString(Entry.Properties['path'],'');
     HubFile^.Size:=TPasJSON.GetInt64(Entry.Properties['size'],-1);
     HubFile^.OID:=TPasJSON.GetString(Entry.Properties['oid'],'');
     HubFile^.SHA256:='';

     // A file in LFS with the SHA-256 and the size of its object
     LFS:=Entry.Properties['lfs'];
     if LFS is TPasJSONItemObject then begin
      HubFile^.SHA256:=TPasLLMUTF8String(LowerCase(string(TPasJSON.GetString(TPasJSONItemObject(LFS).Properties['oid'],''))));
      HubFile^.Size:=TPasJSON.GetInt64(TPasJSONItemObject(LFS).Properties['size'],HubFile^.Size);
      if not IsHex(HubFile^.SHA256,64) then begin
       raise EPasLLMHub.Create(('Listing of '+Describe(aRepository,HubFile^.Path))+' has no SHA-256 for its LFS object');
      end;
     end;

     if (length(HubFile^.Path)=0) or (HubFile^.Size<0) then begin
      raise EPasLLMHub.Create(('Listing of '+Describe(aRepository,''))+' holds a file without a path or a size');
     end;

    end;
   finally
    FreeAndNil(JSON);
   end;

   // The next page, where the response links one
   NextURL:=NextPageURL(Response.Header('Link'),Response.FinalURL);
   if (length(NextURL)>0) and (NextURL=URL) then begin
    raise EPasLLMHub.Create(('Listing of '+Describe(aRepository,''))+' links a page to itself');
   end;
   URL:=NextURL;

  until length(URL)=0;
 finally
  FreeAndNil(Body);
  SetLength(result,Count);
 end;

end;

// Downloads one file into its part file, continuing what an earlier attempt left there, and moves it onto its target
// once it matches the listing
procedure TPasLLMHub.FetchFile(const aRepository:TPasLLMUTF8String;const aFile:TPasLLMHubFile);
var Target,Part,Folder,Failure:string;
    URL:TRNLRawByteString;
    Response:TRNLHTTPResponse;
    Existing:TPasLLMInt64;
    Attempt,StatusCode:TPasLLMInt32;
    Done,Matching,Mismatch:boolean;
begin

 // A target from an earlier download that matches the listing stays, and a part file beside it goes
 Target:=string(LocalFileName(aFile));
 Part:=Target+'.part';
 if Verified(Target,aFile) then begin
  DiscardFile(Part);
  Report(aRepository,aFile);
  exit;
 end;
 Folder:=ExtractFileDir(Target);
 if (length(Folder)>0) and not ForceDirectories(Folder) then begin
  raise EPasLLMHub.Create('Could not create the folder '+Folder);
 end;

 URL:=(((((BaseURL+'/')+TRNLRawByteString(aRepository))+'/resolve/')+EncodeURLComponent(fRevision,false))+'/')+
      EncodeURLComponent(aFile.Path,true);
 Failure:='';
 Mismatch:=false;
 StatusCode:=0;
 Attempt:=0;
 try
  repeat
   inc(Attempt);

   // A part file as long as the file needs no request, and a longer one is of no use
   Existing:=LocalFileSize(Part);
   if Existing>=aFile.Size then begin
    if Verified(Part,aFile) then begin
     MoveOnto(Part,Target);
     Report(aRepository,aFile);
     exit;
    end;
    DiscardFile(Part);
    Existing:=0;
   end;

   // From where the part file ends, through every redirect, with the hash over the whole file
   fCurrentFile:=aFile;
   fClient.OnProgress:=ClientProgress;
   try
    Done:=fClient.Download(URL,Part,Response,true,RequestHeaders);
   finally
    fClient.OnProgress:=nil;
   end;

   if Done and ((Response.StatusCode=200) or (Response.StatusCode=206)) then begin

    // Size and hash decide before the part file may replace the target
    if length(aFile.SHA256)>0 then begin
     Matching:=((Response.BodySize=aFile.Size) and (LocalFileSize(Part)=aFile.Size)) and
               (HexDigits(Response.BodySHA256,SizeOf(TRNLSHA256Hash))=aFile.SHA256);
    end else begin
     Matching:=Verified(Part,aFile);
    end;
    if Matching then begin
     MoveOnto(Part,Target);
     Report(aRepository,aFile);
     exit;
    end;
    DiscardFile(Part);

    // The bytes of an earlier attempt may be the wrong ones, so a continued file gets another try from the start
    Failure:=('size or hash differs from the listing, '+IntToStr(Response.BodySize))+' bytes arrived';
    Mismatch:=true;
    StatusCode:=0;
    if Existing<=0 then begin
     break;
    end;

   end else if Done then begin

    // A range the server does not have means a part file that does not belong to this file
    if Response.StatusCode=416 then begin
     DiscardFile(Part);
     Failure:=StatusText(Response);
     Mismatch:=false;
     StatusCode:=Response.StatusCode;
     continue;
    end;

    // A server error may pass, and the part file stays for the next attempt
    if Response.StatusCode>=500 then begin
     Failure:=StatusText(Response);
     Mismatch:=false;
     StatusCode:=Response.StatusCode;
     continue;
    end;

    // Any other answer ends the download
    raise EPasLLMHub.Create((('Download of '+Describe(aRepository,aFile.Path))+' failed: ')+StatusText(Response),
                            Response.StatusCode);

   end else begin

    // A broken connection or a timeout leaves the part file to continue, a range other than the one asked for
    // does not
    case Response.Result_ of
     RNL_HTTP_RESULT_CANCELLED:begin
      raise EPasLLMHubCancelled.Create(('Download of '+Describe(aRepository,aFile.Path))+' cancelled');
     end;
     RNL_HTTP_RESULT_RANGE_MISMATCH:begin
      DiscardFile(Part);
     end;
     RNL_HTTP_RESULT_CONNECTION_CLOSED,
     RNL_HTTP_RESULT_TIMEOUT:begin
     end;
     else begin
      raise EPasLLMHub.Create((('Download of '+Describe(aRepository,aFile.Path))+' failed: ')+
                              TransportFailure(Response));
     end;
    end;
    Failure:=TransportFailure(Response);
    Mismatch:=false;
    StatusCode:=0;

   end;

  until Attempt>=fMaximumAttempts;

  if Mismatch then begin
   raise EPasLLMHubIntegrity.Create((('Download of '+Describe(aRepository,aFile.Path))+' failed: ')+Failure);
  end;
  raise EPasLLMHub.Create((((('Download of '+Describe(aRepository,aFile.Path))+' failed after ')+IntToStr(Attempt))+
                          ' attempts: ')+Failure,StatusCode);

 except

  // An empty part file, which the HTTP client opens before the first byte, is of no use to the next download
  if LocalFileSize(Part)=0 then begin
   SysUtils.DeleteFile(Part);
  end;
  raise;

 end;

end;

function TPasLLMHub.List(const aRepository:TPasLLMUTF8String):TPasLLMHubFileDynamicArray;
begin
 Connect;
 try
  result:=ListFiles(aRepository);
 finally
  Disconnect;
 end;
end;

function TPasLLMHub.Select(const aFiles:TPasLLMHubFileDynamicArray):TPasLLMHubFileDynamicArray;
var Index,Count:TPasLLMSizeInt;
    HubFile:PPasLLMHubFile;
begin
 result:=nil;
 SetLength(result,length(aFiles));
 Count:=0;
 for Index:=0 to length(aFiles)-1 do begin
  HubFile:=@aFiles[Index];
  if Matches(HubFile^.Path) then begin
   result[Count]:=HubFile^;
   inc(Count);
  end;
 end;
 SetLength(result,Count);
end;

function TPasLLMHub.LocalFileName(const aFile:TPasLLMHubFile):TPasLLMUTF8String;
begin
 if not IsSafePath(aFile.Path) then begin
  raise EPasLLMHub.Create(('Unsafe path in the listing: "'+string(aFile.Path))+'"');
 end;
 result:=TPasLLMUTF8String(StringReplace(string(aFile.Path),'/',PathDelim,[rfReplaceAll]));
 if length(fDirectory)>0 then begin
  result:=TPasLLMUTF8String(IncludeTrailingPathDelimiter(string(fDirectory)))+result;
 end;
end;

procedure TPasLLMHub.DownloadFile(const aRepository:TPasLLMUTF8String;const aFile:TPasLLMHubFile);
begin
 CheckRepository(aRepository);
 Connect;
 try
  fTotal:=aFile.Size;
  fDoneBefore:=0;
  FetchFile(aRepository,aFile);
 finally
  Disconnect;
 end;
end;

function TPasLLMHub.Download(const aRepository:TPasLLMUTF8String):TPasLLMHubFileDynamicArray;
var Index:TPasLLMSizeInt;
    HubFile:PPasLLMHubFile;
begin
 Connect;
 try

  // The files to fetch, every one of them checked to stay below Directory before the first arrives
  result:=Select(ListFiles(aRepository));
  fTotal:=0;
  for Index:=0 to length(result)-1 do begin
   HubFile:=@result[Index];
   if not IsSafePath(HubFile^.Path) then begin
    raise EPasLLMHub.Create(((('Unsafe path in the listing of '+Describe(aRepository,''))+': "')+
                             string(HubFile^.Path))+'"');
   end;
   inc(fTotal,HubFile^.Size);
  end;

  // One after the other
  fDoneBefore:=0;
  for Index:=0 to length(result)-1 do begin
   HubFile:=@result[Index];
   FetchFile(aRepository,HubFile^);
   inc(fDoneBefore,HubFile^.Size);
  end;

 finally
  Disconnect;
 end;
end;

end.
